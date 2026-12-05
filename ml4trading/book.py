"""The integer-share book: predictions -> trades -> a dollar equity curve.

The walk visits the decision periods in order, carrying ``equity`` (starts at the capital basis)
and the previous share book. At period t:

1. TRADEABLE names are those with an entry price (open_px) and an exit price this period. The
   trader turns their predictions into target weights (``ml4trading.trader``): the run's own,
   or the one ``traders`` gives the period (off by default).
2. Held names that are not tradeable this period are CARRIED (``ml4trading.sizing``).
3. Shares are sized at the entry prices against the budget: the whole equity when the run
   reinvests (the default), else min(capital, equity) -- gains above the capital basis stay in
   cash. With a ``Sleeve`` (off by default) the budget is split every period: the sleeve's
   fraction goes to its one symbol, sized under its own trader, and the rest to the model's
   book, traded as an account of that size.
4. Costs: each name's change of shares is split into entry/exit legs at its entry price
   (``ml4trading.costs``); short notional pays a borrow fee per period. Given the liquidity
   inputs (``ml4trading.impact``), each order also pays its price impact (``impact``), and
   the impact-aware order rules apply: rule A inside the trader and the sizing, rule B (the
   participation cap) on the sized shares. The session-close exits of an intraday book pay no
   impact.
5. Gross P&L: shares x (exit - entry) + shares x entry x div_ret (longs receive dividends,
   shorts pay them). Overnight the exit is the next period's open, so a position held across
   periods telescopes exactly; intraday the exit is the period's close and the book is
   flattened at every session's last period (the flattening exit legs are charged there).
6. ret_t = net$_t / equity_before_t and equity grows by net$_t. Equity <= 0 is ruin: nothing is
   held afterwards.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ml4trading.config import SESSION_MINUTES, TRADING_DAYS_PER_YEAR, RunConfig, TraderConfig
from ml4trading.costs import leg_amounts, leg_cost
from ml4trading.impact import LIQUIDITY_COLUMNS, OrderImpact, cap_participation, needs_liquidity
from ml4trading.sizing import carried_value, size_shares
from ml4trading.trader import target_weights

#: One row per (period, symbol) held before or after the period's trades: the share change,
#: the symbol's own gross P&L and its costs, split by leg so a trade can be costed exactly
#: (``ml4trading.metrics.trade_stats``). ``close_*`` is the intraday session-close exit;
#: ``session_end`` marks the period it happens in.
POSITION_COLUMNS = [
    "period",
    "symbol",
    "prev_shares",
    "shares",
    "price",
    "exit_price",
    "gross",
    "entry_spread",
    "entry_commission",
    "exit_spread",
    "exit_commission",
    "close_spread",
    "close_commission",
    "borrow",
    "traded",
    "session_end",
    "impact",
]
#: Per-period tallies of the impact model and its order rules, 0 without impact:
#: ``impact_missing`` orders priced without a usable sigma / ADV (charged nothing),
#: ``gate_passed`` / ``gate_dropped`` selected names passing the plain cost gate / failing only
#: rule A's impact-aware one, ``orders`` / ``orders_capped`` orders before rule B / scaled down
#: by it, ``entries_trimmed`` entry legs it trimmed back to the budget, ``over_budget`` 1 when
#: nothing was left to trim.
IMPACT_COUNTS = [
    "impact_missing",
    "gate_passed",
    "gate_dropped",
    "orders",
    "orders_capped",
    "entries_trimmed",
    "over_budget",
]


@dataclass(frozen=True)
class Sleeve:
    """A fixed fraction of every period's budget held in one symbol beside the model's book: a
    static mix, rebalanced each period. The sleeve is sized as a one-name book of
    ``fraction`` x the budget at weight 1 under ``trader`` (its own per-name cap, sizing
    friction and gross cap); the model's predictions are traded as an account of
    (1 - ``fraction``) x the budget under the run's trader (its cost gate and sizing see that
    smaller account). ``fraction`` 0 is the model's book alone, 1 the symbol held alone."""

    symbol: str
    fraction: float
    trader: TraderConfig

    def __post_init__(self):
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(f"sleeve fraction {self.fraction} is outside [0, 1]")


def periods_per_year(k: int) -> float:
    """Decision periods per trading year: 252 x 390 / K up to one session, 252 / N for N-session
    periods."""
    if k > SESSION_MINUTES:
        return TRADING_DAYS_PER_YEAR / (k // SESSION_MINUTES)
    return TRADING_DAYS_PER_YEAR * SESSION_MINUTES / k


def run_book(
    predictions: pd.DataFrame,
    panel: pd.DataFrame,
    periods,
    cfg: RunConfig,
    liquidity: pd.DataFrame | None = None,
    traders: Mapping[pd.Timestamp, TraderConfig] | None = None,
    sleeve: Sleeve | None = None,
):
    """Walk ``periods`` (period keys, ascending). ``predictions``: period, symbol, prediction.
    ``panel``: the labelled panel rows (``ml4trading.periods``) of every symbol that can be
    predicted. ``liquidity`` (``ml4trading.impact.liquidity``; None = no price impact): each
    session's sigma and ADV per symbol, required when ``cfg`` charges or reacts to impact.
    ``traders`` (None = none): {period: TraderConfig} -- each listed period is traded under
    that trader instead of ``cfg.trader`` (its selection, caps, cost gate, sizing and order
    rules), e.g. a month that holds fewer names or a sleeve with another per-name cap. A key
    is any datetime-like (``pd.Timestamp(key)``: an np.datetime64, a date, a string); a key
    that is no period of ``periods`` is ignored, so a schedule may run past the walk (e.g. to
    the data's last session, which has no exit).
    ``sleeve`` (None = none): a ``Sleeve``, the static mix of the module docstring, step 3;
    its symbol must be in ``panel`` and in none of ``predictions``, and it takes no price
    impact (``liquidity`` must be None).
    Returns (per-period frame, long-form positions frame)."""
    if traders is None:
        traders = {}
    else:
        keyed = {pd.Timestamp(k): t for k, t in traders.items()}
        if len(keyed) != len(traders):
            raise ValueError("two keys of traders name the same period")
        traders = keyed
    if liquidity is None and any(
        needs_liquidity(replace(cfg, trader=t)) for t in {cfg.trader, *traders.values()}
    ):
        raise ValueError("price impact or an impact-aware order rule needs the liquidity inputs")
    if sleeve is not None:
        if liquidity is not None:
            raise ValueError("a sleeve takes no price impact: pass liquidity=None")
        if (predictions["symbol"] == sleeve.symbol).any():
            raise ValueError(f"the predictions already hold the sleeve's {sleeve.symbol}")
    periods = list(pd.DatetimeIndex(periods).sort_values())
    marks = panel[np.isfinite(panel["open_px"]) & (panel["open_px"] > 0)]
    marks = marks[np.isfinite(marks["exit_px"]) & (marks["exit_px"] > 0)]
    marks = marks[marks["period"].isin(set(periods))]
    if liquidity is not None:
        marks = marks.merge(
            liquidity[LIQUIDITY_COLUMNS], on=["session", "symbol"], how="left", validate="m:1"
        )
    marks_by_period = {p: g for p, g in marks.groupby("period", sort=False)}
    preds = predictions.dropna(subset=["prediction"])
    preds_by_period = {p: g for p, g in preds.groupby("period", sort=False)}
    session_of = {p: p.normalize() for p in periods}
    last_of_session = {}
    for p in periods:
        last_of_session[session_of[p]] = p

    costs = cfg.costs
    borrow_per_period = costs.borrow_rate_annual / periods_per_year(cfg.K)
    equity = float(cfg.capital)
    prev: dict = {}
    last_price: dict = {}
    rows, pos_rows = [], []
    prev_session = None
    for p in periods:
        trader = traders.get(p, cfg.trader)
        equity_before = equity
        m = marks_by_period.get(p)
        if m is None:
            m = marks.iloc[:0]
        if not cfg.hold_overnight and session_of[p] != prev_session:
            prev = {}  # intraday: every session opens flat
        prev_session = session_of[p]
        prices = dict(zip(m["symbol"], m["open_px"].astype(float), strict=True))
        exits = dict(zip(m["symbol"], m["exit_px"].astype(float), strict=True))
        divs = dict(zip(m["symbol"], m["div_ret"].astype(float), strict=True))
        budget = equity if cfg.reinvest else min(cfg.capital, equity)
        impact = aware = None
        tally = dict.fromkeys(IMPACT_COUNTS, 0)
        if liquidity is not None:
            impact = OrderImpact(
                costs,
                dict(zip(m["symbol"], m["sigma"].astype(float), strict=True)),
                dict(zip(m["symbol"], m["adv"].astype(float), strict=True)),
                equity_before,
            )
            aware = impact if trader.impact_aware else None
        if equity <= 0:
            shares: dict = {}
        else:
            model_budget, model_capital, model_prev = budget, cfg.capital, prev
            if sleeve is not None:  # the model's part of the account (module docstring, 3)
                model_budget = budget * (1.0 - sleeve.fraction)
                model_capital = cfg.capital * (1.0 - sleeve.fraction)
                model_prev = {sym: n for sym, n in prev.items() if sym != sleeve.symbol}
            scored = preds_by_period.get(p)
            weights = {}
            if scored is not None:
                s = scored.merge(m[["symbol", "open_px"]], on="symbol", how="inner")
                weights = target_weights(
                    s.sort_values("symbol", kind="stable"),
                    trader=trader,
                    costs=costs,
                    capital=model_budget if cfg.reinvest else model_capital,
                    hold_overnight=cfg.hold_overnight,
                    impact=aware,
                )
            carried = {sym: last_price.get(sym, np.nan) for sym in model_prev if sym not in prices}
            shares = size_shares(
                weights,
                prices,
                model_budget,
                model_prev,
                carried,
                trader=trader,
                costs=costs,
                impact=aware,
            )
            if sleeve is not None:
                shares |= _sleeve_shares(sleeve, budget, prices, prev, last_price, costs)
            if impact is not None and trader.participation_cap > 0:
                # the sizing's own budget (sizing.dollar_targets): what the trim may refill
                limit = trader.gross_exposure_cap * budget - carried_value(prev, carried)
                shares, counts = cap_participation(
                    prev, shares, prices, impact, trader.participation_cap, limit
                )
                tally |= counts
        if aware is not None:
            tally |= aware.counts

        # per-symbol accounting: every name held before or after this period's trades
        flatten = not cfg.hold_overnight and last_of_session[session_of[p]] == p
        recs = []
        for sym in sorted(set(prev) | set(shares)):
            before, after = prev.get(sym, 0.0), shares.get(sym, 0.0)
            px = prices.get(sym)
            r = {
                "period": p,
                "symbol": sym,
                "prev_shares": before,
                "shares": after,
                "price": px,
                "exit_price": exits.get(sym) if px is not None else None,
                "gross": 0.0,
                "entry_spread": 0.0,
                "entry_commission": 0.0,
                "exit_spread": 0.0,
                "exit_commission": 0.0,
                "close_spread": 0.0,
                "close_commission": 0.0,
                "borrow": 0.0,
                "traded": 0.0,
                "impact": 0.0,
            }
            if px is not None:  # a carried name (no price) cannot trade
                entry, exit_ = leg_amounts(before, after)
                r["entry_spread"], r["entry_commission"] = leg_cost(entry, 0.0, px, costs)
                r["exit_spread"], r["exit_commission"] = leg_cost(0.0, exit_, px, costs)
                r["traded"] = (entry + exit_) * px
                r["gross"] = after * (exits[sym] - px) + after * px * divs[sym]
                if impact is not None and entry + exit_ > 0:
                    r["impact"] = impact.cost(sym, entry + exit_, px)
                    tally["impact_missing"] += not impact.usable(sym)
            mark = px if px is not None else last_price.get(sym, np.nan)
            if after < 0 and mark == mark:
                r["borrow"] = abs(after) * mark * borrow_per_period
            if flatten and after:  # intraday: the session-close exit of what is held
                close_px = exits.get(sym, last_price.get(sym, np.nan))
                if close_px == close_px:
                    r["close_spread"], r["close_commission"] = leg_cost(
                        0.0, abs(after), close_px, costs
                    )
                    r["traded"] += abs(after) * close_px
            recs.append(r)

        spread_cost = sum(r["entry_spread"] + r["exit_spread"] + r["close_spread"] for r in recs)
        commission = sum(
            r["entry_commission"] + r["exit_commission"] + r["close_commission"] for r in recs
        )
        gross = sum(r["gross"] for r in recs)
        borrow = sum(r["borrow"] for r in recs)
        traded = sum(r["traded"] for r in recs)
        impact_cost = sum(r["impact"] for r in recs)
        net = gross - spread_cost - commission - borrow - impact_cost
        equity = equity_before + net
        rows.append(
            {
                "period": p,
                "session": session_of[p],
                "equity_before": equity_before,
                "gross": gross,
                "spread_cost": spread_cost,
                "commission": commission,
                "borrow": borrow,
                "net": net,
                "ret": net / equity_before if equity_before > 0 else 0.0,
                "equity": equity,
                "n_positions": sum(1 for n in shares.values() if n),
                "traded_notional": traded,
                "impact_cost": impact_cost,
                **tally,
            }
        )
        for r in recs:
            r["session_end"] = flatten
        pos_rows.extend(recs)
        last_price.update(prices)
        prev = shares
    book = pd.DataFrame(rows)
    positions = pd.DataFrame(pos_rows, columns=POSITION_COLUMNS)
    return book, positions


def _sleeve_shares(
    sleeve: Sleeve, budget: float, prices: dict, prev: dict, last_price: dict, costs
) -> dict:
    """The sleeve's shares this period: its symbol at weight 1 of ``sleeve.fraction`` x
    ``budget``, sized like any one-name book (carried at its last price when it has none)."""
    sym = sleeve.symbol
    held = {sym: prev[sym]} if prev.get(sym) else {}
    weights = {sym: 1.0} if sym in prices else {}
    carried = {sym: last_price.get(sym, np.nan) for sym in held if sym not in prices}
    part = budget * sleeve.fraction
    return size_shares(weights, prices, part, held, carried, trader=sleeve.trader, costs=costs)


def daily_values(
    book: pd.DataFrame,
    positions: pd.DataFrame,
    k: int,
    daily_panel: pd.DataFrame | None = None,
    dividends: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """The account valued once per trading day: one row per session with ``equity_before`` (at
    that session's open), ``equity`` (at the next session's open), ``ret`` and ``gross_ret``
    (the same change before the period's costs), and ``residual`` (see below).

    Up to one session per period (K <= 390) this is the book itself, summed per session.

    For N-session periods (K = 390 x N) the book only values the account when it trades, so
    each block is re-marked every day: every position bought at the block's open is valued at
    each later session's open (``daily_panel``: the K = 390 panel of the held names; a day
    without a bar keeps the last mark) and at the block's exit price on its last day; each
    dividend is credited on the day whose open-to-open span holds its ex-date, at the block's
    entry price, exactly as the block itself books it; the block's costs fall on its first day.
    The last day then lands on the book's own block-end equity; ``residual`` is whatever had to
    be added there to make it so (zero unless a name's data skips the block's boundaries)."""
    if k <= SESSION_MINUTES:
        g = book.groupby("session", sort=True)
        gross_ret = (book["gross"] / book["equity_before"].where(book["equity_before"] > 0)).fillna(
            0.0
        )
        return pd.DataFrame(
            {
                "session": list(g.groups),
                "equity_before": g["equity_before"].first().to_numpy(),
                "equity": g["equity"].last().to_numpy(),
                "ret": g["ret"].sum().to_numpy(),
                "gross_ret": gross_ret.groupby(book["session"]).sum().to_numpy(),
                "residual": 0.0,
            }
        )
    from ml4trading.periods import dividend_returns, nyse_sessions

    sessions = nyse_sessions()
    n = k // SESSION_MINUTES
    opens = {s: g.set_index("session")["open_px"] for s, g in daily_panel.groupby("symbol")}
    divs = {
        s: g
        for s, g in (
            dividends
            if dividends is not None
            else pd.DataFrame(columns=["symbol", "ex_date", "div_ret"])
        ).groupby("symbol")
    }
    held_by_period = {
        p: g[(g["shares"] != 0) & g["price"].notna()] for p, g in positions.groupby("period")
    }
    rows = []
    for b in book.itertuples(index=False):
        pos = sessions.get_loc(b.period)
        days = sessions[pos : pos + n]
        bounds = sessions[pos + 1 : pos + n + 1]  # each day's open-to-open end
        costs = b.spread_cost + b.commission + b.borrow + getattr(b, "impact_cost", 0.0)
        change = np.zeros(len(days))  # cumulative mark-to-market P&L at each day's END
        held = held_by_period.get(b.period)
        for h in [] if held is None else held.itertuples(index=False):
            px = opens.get(h.symbol, pd.Series(dtype=float))
            marks = px.reindex(bounds[:-1]).ffill().fillna(h.price).to_numpy(dtype=float)
            marks = np.append(marks, h.exit_price)
            d = divs.get(h.symbol)
            div = np.zeros(len(days))
            if d is not None:
                div = dividend_returns(
                    days.to_numpy(), bounds.to_numpy(), d["ex_date"].to_numpy(), d["div_ret"]
                )
            change += h.shares * (marks - h.price) + h.shares * h.price * np.cumsum(div)
        values = b.equity_before - costs + change
        residual = b.equity - values[-1]
        values[-1] = b.equity
        before = np.concatenate(([b.equity_before], values[:-1]))
        gross_step = np.diff(np.concatenate(([b.equity_before], values)))
        gross_step[0] += costs
        with np.errstate(divide="ignore", invalid="ignore"):
            ret = np.where(before > 0, values / before - 1.0, 0.0)
            gross_ret = np.where(before > 0, gross_step / before, 0.0)
        for j, day in enumerate(days):
            rows.append(
                {
                    "session": day,
                    "equity_before": before[j],
                    "equity": values[j],
                    "ret": ret[j],
                    "gross_ret": gross_ret[j],
                    "residual": residual if j == len(days) - 1 else 0.0,
                }
            )
    return pd.DataFrame(rows)
