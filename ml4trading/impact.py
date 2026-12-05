"""Square-root price impact of the simulated account's orders when N users follow the same
recommendations, and the participation cap that limits it. Off by default
(``CostConfig.impact_users`` = 0, ``TraderConfig.impact_aware`` False,
``TraderConfig.participation_cap`` 0): a book only charges impact when it is given the liquidity
inputs built here.

The impact of an order in stock i at the open of session t, as a fraction of the price, follows
the square-root law of price impact (Tóth, Lempérière, Deremble, de Lataillade, Kockelkoren &
Bouchaud 2011, "Anomalous price impact and the critical nature of liquidity in financial
markets", Physical Review X 1, 021006; the same square-root dependence on the traded fraction
of daily volume is estimated in Almgren, Thum, Hauptmann & Li 2005, "Direct estimation of equity
market impact", Risk 18(7)):

    I(i, t) = Y x sigma(i, t) x sqrt(Q(i, t) / ADV(i, t))

* sigma: the standard deviation (ddof 1) of the stock's daily close-to-close returns (a daily
  close is the session's last 30-minute bar close) over its 20 sessions ending t - 1: the
  ``Volatility_20d`` feature (ml4trading/features/daily.py) of the previous session, known
  before t's open;
* ADV: the median daily dollar volume over the same 20 sessions, a session's dollar volume
  being the sum over its 30-minute bars of close x volume;
* Q: the dollars all N users trade in the stock at that open. Each user holds an
  ``impact_account`` account traded like the simulated one, so Q = N x |order notional| x
  ``impact_account`` / V(t), V(t) the simulated account's value before the open; with
  ``impact_compounding`` the users' accounts grow like the simulated one, Q = N x |order
  notional|. An order is the whole change of a position: a sign flip trades |before| + |after|;
* Y: ``impact_coef``.

A buy or a cover fills at open x (1 + I), a sell or a short at open x (1 - I); the book charges
the same dollars, I x the order's notional, as a cost line (``impact``). The impact is
temporary: closes, marks and labels do not move. A traded name without a usable sigma or ADV
(missing or not positive: a symbol's first 21 sessions of data, or a run of sessions without
volume) pays no impact; the book counts those orders (``impact_missing``).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from ml4trading.config import SESSION_MINUTES, CostConfig, RunConfig
from ml4trading.costs import leg_amounts
from ml4trading.data import load_bars
from ml4trading.periods import period_keys

#: Sessions in the volatility and the median dollar volume windows.
LOOKBACK = 20
LIQUIDITY_COLUMNS = ["session", "symbol", "sigma", "adv"]


def liquidity(bars: pd.DataFrame) -> pd.DataFrame:
    """One row per (session, symbol) of ``bars`` (30-minute bars, ``ml4trading.data.load_bars``)
    with the ``sigma`` and ``adv`` an order at that session's open sees (module docstring):
    each computed over the symbol's own 20 sessions of data before it, NaN until 20 exist."""
    if bars.empty:
        return pd.DataFrame(columns=LIQUIDITY_COLUMNS)
    frame = bars.assign(
        session=period_keys(bars["ts"], SESSION_MINUTES).to_numpy(),
        dollar_volume=bars["close"] * bars["volume"],
    )
    daily = (
        frame.groupby(["symbol", "session"], sort=True, observed=True)
        .agg(close=("close", "last"), dollar_volume=("dollar_volume", "sum"))
        .reset_index()
    )
    by_symbol = daily.groupby("symbol", sort=False, observed=True)
    ret = by_symbol["close"].pct_change(fill_method=None)
    sigma = ret.groupby(daily["symbol"], sort=False).transform(
        lambda r: r.rolling(LOOKBACK).std().shift(1)
    )
    adv = by_symbol["dollar_volume"].transform(lambda v: v.rolling(LOOKBACK).median().shift(1))
    return pd.DataFrame(
        {
            "session": daily["session"],
            "symbol": daily["symbol"],
            "sigma": sigma.to_numpy(dtype=float),
            "adv": adv.to_numpy(dtype=float),
        }
    )


def load_liquidity(data_dir: Path, symbols: list[str]) -> pd.DataFrame:
    """``liquidity`` of ``symbols``' bars in ``data_dir``."""
    return liquidity(load_bars(data_dir, symbols))


def needs_liquidity(cfg: RunConfig) -> bool:
    """Whether ``cfg`` charges or reacts to price impact (then the book needs ``liquidity``)."""
    t = cfg.trader
    return cfg.costs.impact_users > 0 or t.impact_aware or t.participation_cap > 0


def usable(sigma: float, adv: float) -> bool:
    """Whether a name's sigma and ADV can price an order: both finite and positive."""
    return 0 < sigma < math.inf and 0 < adv < math.inf


def impact_rate(
    notional: float, sigma: float, adv: float, users: float, coef: float, scale: float
) -> float:
    """I = Y x sigma x sqrt(N x |notional| x scale / ADV) (module docstring); ``scale`` is
    account / V(t), or 1 under compounding. 0 when sigma or ADV is not usable."""
    if not usable(sigma, adv):
        return 0.0
    return coef * sigma * math.sqrt(users * abs(notional) * scale / adv)


class OrderImpact:
    """One period's impact model: what an order of the simulated account costs at this open,
    given each tradeable name's sigma and ADV and the account's value before the open. It also
    tallies what the impact-aware rules did this period (``counts``)."""

    def __init__(self, costs: CostConfig, sigma: dict, adv: dict, equity_before: float):
        self.users = float(costs.impact_users)
        self.coef = float(costs.impact_coef)
        if costs.impact_compounding:
            self.scale = 1.0
        else:  # a ruined account (V <= 0) only liquidates: no impact is charged on it
            self.scale = costs.impact_account / equity_before if equity_before > 0 else 0.0
        self.sigma, self.adv = sigma, adv
        self.counts = {"gate_passed": 0, "gate_dropped": 0}

    def usable(self, sym) -> bool:
        return usable(self.sigma.get(sym, math.nan), self.adv.get(sym, math.nan))

    def rate(self, sym, notional: float) -> float:
        """I of an order of |notional| dollars of ``sym`` in the simulated account."""
        return impact_rate(
            notional,
            self.sigma.get(sym, math.nan),
            self.adv.get(sym, math.nan),
            self.users,
            self.coef,
            self.scale,
        )

    def rates(self, symbols, notional) -> np.ndarray:
        """``rate`` of each (symbol, notional) pair."""
        return np.array([self.rate(s, n) for s, n in zip(symbols, notional, strict=True)])

    def cost(self, sym, shares: float, px: float) -> float:
        """Dollars an order of |shares| shares at ``px`` pays: I x its notional."""
        notional = abs(shares) * px
        return self.rate(sym, notional) * notional if notional > 0 else 0.0

    def max_notional(self, sym, participation: float) -> float:
        """The largest |order notional| whose Q stays within ``participation`` x ADV; infinite
        when nothing is charged (no users, or no usable sigma / ADV)."""
        per_dollar = self.users * self.scale
        if per_dollar <= 0 or not self.usable(sym):
            return math.inf
        return participation * self.adv[sym] / per_dollar


def cap_participation(
    prev: dict, planned: dict, prices: dict, impact: OrderImpact, participation: float, limit: float
) -> tuple[dict, dict]:
    """Rule B: every order (a name whose shares change, at a price) is scaled down, in whole
    shares from the previous position toward the planned one, until its Q is at most
    ``participation`` x ADV. A capped exit keeps part of an old position; when that pushes the
    book's gross dollars above ``limit`` (the sizing budget: gross_exposure_cap x the budget,
    minus what carried names reserve) and above the uncapped plan's own gross, the entry legs
    (the shares that grow |position|) are all trimmed by one common fraction, rounded down to
    whole shares, back within it. Returns (the capped shares, the book's tallies of it:
    ``orders``, ``orders_capped``, ``entries_trimmed`` and ``over_budget``, 1 when no entry was
    left to trim and the book stays above its limit)."""
    out = dict(planned)
    orders = capped = 0
    for sym in sorted(set(prev) | set(planned)):
        px = prices.get(sym)
        if px is None:  # carried: cannot trade
            continue
        before, target = prev.get(sym, 0.0), planned.get(sym, 0.0)
        if target == before:
            continue
        orders += 1
        top = impact.max_notional(sym, participation)
        if math.isinf(top):
            continue
        most = float(math.floor(top / px + 1e-9))
        if abs(target - before) > most:
            capped += 1
            new = before + math.copysign(most, target - before)
            if new:
                out[sym] = new
            else:
                out.pop(sym, None)

    def gross(book: dict) -> float:
        return sum(abs(n) * prices[s] for s, n in book.items() if s in prices)

    trimmed = over = 0
    allowed = max(limit, gross(planned))
    excess = gross(out) - allowed
    if capped and excess > 1e-9:
        legs = {}
        for s, n in out.items():
            if s in prices:
                entry = leg_amounts(prev.get(s, 0.0), n)[0]
                if entry > 0:
                    legs[s] = entry
        room = sum(e * prices[s] for s, e in legs.items())
        if room <= 0:
            over = 1
        else:
            keep_frac = max(0.0, 1.0 - excess / room)
            for s, entry in sorted(legs.items()):
                keep = float(math.floor(entry * keep_frac))
                if keep == entry:
                    continue
                trimmed += 1
                n, before = out[s], prev.get(s, 0.0)
                size = keep if before * n < 0 or before == 0 else abs(before) + keep
                if size:
                    out[s] = math.copysign(size, n)
                else:
                    out.pop(s)
            if gross(out) > allowed + 1e-9:
                over = 1
    return out, {
        "orders": orders,
        "orders_capped": capped,
        "entries_trimmed": trimmed,
        "over_budget": over,
    }
