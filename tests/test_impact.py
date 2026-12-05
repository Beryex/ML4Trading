import math

import numpy as np
import pandas as pd
import pytest

from ml4trading import config
from ml4trading.book import IMPACT_COUNTS, POSITION_COLUMNS, daily_values, run_book
from ml4trading.config import CostConfig, TraderConfig
from ml4trading.impact import (
    OrderImpact,
    cap_participation,
    impact_rate,
    liquidity,
)
from ml4trading.metrics import summarize
from ml4trading.periods import nyse_sessions
from ml4trading.trader import target_weights

TZ = "America/New_York"
NO_COSTS = {
    "costs.spread_bps": 0.0,
    "costs.commission_per_share": 0.0,
    "costs.commission_min_per_order": 0.0,
}


def _bars(closes, volumes, symbol="AAA", bars_per_day=2):
    """One symbol's 30-minute bars: session d has ``bars_per_day`` bars, all closing at
    closes[d] with volumes[d] split evenly across them."""
    days = pd.bdate_range("2021-01-04", periods=len(closes))
    rows = []
    for d, c, v in zip(days, closes, volumes, strict=True):
        for j in range(bars_per_day):
            ts = (d + pd.Timedelta("9h30min") + j * pd.Timedelta("30min")).tz_localize(TZ)
            rows.append((ts, symbol, c, c, c, c, v / bars_per_day))
    return pd.DataFrame(rows, columns=["ts", "symbol", "open", "high", "low", "close", "volume"])


def _liq(panel, sigma, adv):
    return panel[["session", "symbol"]].assign(sigma=sigma, adv=adv)


def _panel(opens, symbol="AAA"):
    days = pd.bdate_range("2021-01-04", periods=len(opens))
    opens = np.asarray(opens, dtype=float)
    exit_px = np.append(opens[1:], np.nan)
    return pd.DataFrame(
        {
            "period": days,
            "session": days,
            "symbol": symbol,
            "open": opens,
            "high": opens,
            "low": opens,
            "close": opens,
            "volume": 1e6,
            "open_px": opens,
            "exit_px": exit_px,
            "div_ret": 0.0,
            "y": exit_px / opens - 1,
        }
    )


# -- the formula and its inputs ------------------------------------------------------------


def test_the_square_root_law_on_a_hand_computed_order():
    # 10 users x $10,000 against $100M ADV: Q / ADV = 1e-3, so I = 2% x sqrt(1e-3)
    assert impact_rate(10_000, 0.02, 1e8, 10, 1.0, 1.0) == pytest.approx(0.02 * math.sqrt(1e-3))
    # a $5,000 order of a $10,000 account of 10 users' $20,000 accounts: Q = 10 x $10,000
    assert impact_rate(5_000, 0.02, 1e8, 10, 1.0, 2.0) == pytest.approx(0.02 * math.sqrt(1e-3))
    assert impact_rate(10_000, 0.02, 1e8, 10, 2.0, 1.0) == pytest.approx(0.04 * math.sqrt(1e-3))
    assert impact_rate(10_000, 0.02, 1e8, 0, 1.0, 1.0) == 0.0
    assert impact_rate(10_000, float("nan"), 1e8, 10, 1.0, 1.0) == 0.0
    assert impact_rate(10_000, 0.02, 0.0, 10, 1.0, 1.0) == 0.0


def test_sigma_and_adv_come_from_the_twenty_sessions_before_the_open():
    rng = np.random.default_rng(0)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 30)))
    volumes = rng.integers(1_000, 5_000, 30).astype(float)
    liq = liquidity(_bars(closes, volumes))
    assert liq["sigma"].iloc[:21].isna().all() and liq["adv"].iloc[:20].isna().all()
    t = 25
    returns = closes[1:t] / closes[: t - 1] - 1  # returns ending at session t - 1
    assert liq["sigma"].iloc[t] == pytest.approx(np.std(returns[-20:], ddof=1))
    assert liq["adv"].iloc[t] == pytest.approx(np.median((closes * volumes)[t - 20 : t]))


def test_sigma_and_adv_do_not_read_the_session_they_price():
    rng = np.random.default_rng(1)
    closes = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 30)))
    volumes = rng.integers(1_000, 5_000, 30).astype(float)
    clean = liquidity(_bars(closes, volumes))
    closes[25:], volumes[25:] = closes[25:] * 3.0, volumes[25:] * 7.0
    noisy = liquidity(_bars(closes, volumes))
    pd.testing.assert_frame_equal(clean.iloc[:26], noisy.iloc[:26])


# -- the book ------------------------------------------------------------------------------


def _hold_book(opens, preds, n_users, sigma=0.02, adv=1e8, **over):
    cfg = config.resolve("investment", {**NO_COSTS, "capital": 20_000.0, **over})
    cfg = config.apply_overrides(cfg, {"costs.impact_users": n_users})
    panel = _panel(opens)
    p = panel[["period", "symbol"]].assign(prediction=preds)
    return run_book(p, panel, panel["period"][:-1], cfg, _liq(panel, sigma, adv))


def test_no_users_reproduce_the_book_without_impact():
    panel = _panel([100.0, 101.0, 99.0, 102.0, 103.0])
    preds = panel[["period", "symbol"]].assign(prediction=[0.01, -0.01, 0.02, 0.01, 0.0])
    for over in ({}, {"trader.impact_aware": True}, {"trader.participation_cap": 0.001}):
        cfg = config.resolve("investment", {"capital": 2000.0, **over})
        plain = config.resolve("investment", {"capital": 2000.0})
        want_book, want_pos = run_book(preds, panel, panel["period"][:-1], plain)
        book, pos = run_book(preds, panel, panel["period"][:-1], cfg, _liq(panel, 0.02, 1e6))
        cols = [c for c in want_book.columns if c not in IMPACT_COUNTS]
        pd.testing.assert_frame_equal(book[cols], want_book[cols])
        pd.testing.assert_frame_equal(pos, want_pos)
        assert (book["impact_cost"] == 0).all() and (pos["impact"] == 0).all()


def test_impact_without_its_inputs_is_refused():
    cfg = config.resolve("investment", {"costs.impact_users": 10.0})
    panel = _panel([100.0, 101.0])
    with pytest.raises(ValueError, match="liquidity"):
        run_book(panel[["period", "symbol"]].assign(prediction=0.01), panel, panel["period"], cfg)


def test_a_buy_fills_higher_and_a_sell_lower():
    # buy 200 shares at 100, sell them at 110: the round trip nets 200 x (110 (1 - I2)
    # - 100 (1 + I1)), I priced on 10 users' $20,000 orders (the account is $20,000)
    book, pos = _hold_book([100.0, 110.0, 110.0], [0.01, 0.0, 0.0], 10)
    i1 = 0.02 * math.sqrt(10 * 20_000 / 1e8)
    i2 = 0.02 * math.sqrt(10 * 200 * 110 * (20_000 / book["equity_before"].iloc[1]) / 1e8)
    assert list(pos["shares"]) == [200.0, 0.0]
    assert pos["impact"].tolist() == pytest.approx([i1 * 20_000, i2 * 200 * 110])
    end = book["equity"].iloc[-1]
    assert end == pytest.approx(20_000 + 200 * (110 * (1 - i2) - 100 * (1 + i1)))
    s = summarize(book, 390, pos)
    assert s["total_impact"] == pytest.approx(pos["impact"].sum())
    assert s["mean_trade_pnl"] == pytest.approx(end - 20_000)


def test_a_resize_charges_only_the_change_and_a_flip_both_legs(monkeypatch):
    imp = OrderImpact(CostConfig(impact_users=10.0), {"A": 0.02}, {"A": 1e8}, 20_000.0)
    rate = imp.rate("A", 50 * 100.0)
    assert rate == pytest.approx(0.02 * math.sqrt(10 * 5_000 / 1e8))
    # 100 -> 150 shares and 100 -> -50 shares at 100: orders of 50 and of 150 shares
    panel = _panel([100.0, 100.0, 100.0])
    cfg = config.resolve(
        "investment",
        {**NO_COSTS, "capital": 20_000.0, "trader.sizing_friction_theta": 0.0},
    )
    cfg = config.apply_overrides(cfg, {"costs.impact_users": 10.0})
    resize = iter([{"AAA": 0.5}, {"AAA": 0.75}])
    flip = iter([{"AAA": 0.5}, {"AAA": -0.25}])
    for seq, after, traded in ((resize, 150.0, 50), (flip, -50.0, 150)):
        monkeypatch.setattr("ml4trading.book.target_weights", lambda *a, _s=seq, **k: next(_s))
        book, pos = run_book(
            panel[["period", "symbol"]].assign(prediction=0.01),
            panel,
            panel["period"][:-1],
            cfg,
            _liq(panel, 0.02, 1e8),
        )
        assert list(pos["shares"]) == [100.0, after]
        scale = 20_000 / book["equity_before"].iloc[1]
        i = 0.02 * math.sqrt(10 * traded * 100.0 * scale / 1e8)
        assert pos["impact"].iloc[1] == pytest.approx(i * traded * 100.0)


# -- the order rules -----------------------------------------------------------------------


def test_rule_a_drops_a_name_whose_impact_pushes_its_gate_over_its_prediction():
    trader = TraderConfig(number_of_symbols_to_buy=2, max_symbol_weight=1.0)
    costs = CostConfig(impact_users=100.0, impact_compounding=True)
    scores = pd.DataFrame(
        {"symbol": ["A", "B"], "prediction": [0.02, 0.005], "open_px": [100.0, 100.0]}
    )
    plain = target_weights(scores, trader=trader, costs=costs, capital=1e6, hold_overnight=True)
    assert set(plain) == {"A", "B"}
    # B: $200k planned x 100 users against $1e9 ADV, 3% vol: 2 I = 2 x 3% x sqrt(0.02) = 85 bp
    imp = OrderImpact(costs, {"A": 0.001, "B": 0.03}, {"A": 1e12, "B": 1e9}, 1e6)
    aware = target_weights(
        scores, trader=trader, costs=costs, capital=1e6, hold_overnight=True, impact=imp
    )
    assert aware == pytest.approx({"A": 1.0})
    assert imp.counts == {"gate_passed": 2, "gate_dropped": 1}


def test_rule_b_caps_every_order_at_a_tenth_of_a_percent_of_adv():
    # 10 users, compounding (Q = 10 x the order): at most $1,000 an order on $10M ADV
    imp = OrderImpact(
        CostConfig(impact_users=10.0, impact_compounding=True),
        {"A": 0.02, "B": 0.02},
        {"A": 1e7, "B": 1e7},
        20_000.0,
    )
    out, n = cap_participation({}, {"A": 50.0}, {"A": 100.0}, imp, 0.001, 20_000.0)
    assert out == {"A": 10.0} and n["orders_capped"] == 1
    assert 10 * out["A"] * 100.0 <= 0.001 * 1e7
    out, _ = cap_participation({"A": 50.0}, {}, {"A": 100.0}, imp, 0.001, 20_000.0)
    assert out == {"A": 40.0}  # an exit moves toward flat by at most the cap
    out, _ = cap_participation({"A": 5.0}, {"A": -20.0}, {"A": 100.0}, imp, 0.001, 20_000.0)
    assert out == {"A": -5.0}  # a flip trades |before| + |after| within the cap


def test_rule_b_trims_entries_when_a_capped_exit_overfills_the_budget():
    # switch $10,000 from illiquid A (an order may move 30 shares) into liquid B
    imp = OrderImpact(
        CostConfig(impact_users=10.0, impact_compounding=True),
        {"A": 0.02, "B": 0.02},
        {"A": 3e7, "B": 1e12},
        10_000.0,
    )
    out, n = cap_participation(
        {"A": 100.0}, {"B": 100.0}, {"A": 100.0, "B": 100.0}, imp, 0.001, 10_000.0
    )
    assert out == {"A": 70.0, "B": 30.0}
    assert n == {"orders": 2, "orders_capped": 1, "entries_trimmed": 1, "over_budget": 0}


def test_rule_b_trims_back_to_the_gross_exposure_cap_not_the_whole_budget(monkeypatch):
    # $20,000 at 50% gross: hold 100 A at 100, then switch into B. A's ADV falls to $30M (an
    # order may move 30 shares), so 70 A stay and the 100 B planned would make the book 85% gross;
    # the trim refills only the sizing's 50% (sigma 1e-6: the impact itself costs ~nothing)
    cfg = config.resolve(
        "investment",
        {
            **NO_COSTS,
            "capital": 20_000.0,
            "trader.sizing_friction_theta": 0.0,
            "trader.gross_exposure_cap": 0.5,
            "trader.participation_cap": 0.001,
        },
    )
    cfg = config.apply_overrides(
        cfg, {"costs.impact_users": 10.0, "costs.impact_compounding": True}
    )
    panel = pd.concat([_panel([100.0] * 3, "A"), _panel([100.0] * 3, "B")], ignore_index=True)
    later = panel["period"] > panel["period"].min()
    adv = np.select([panel["symbol"] == "B", later], [1e12, 3e7], 1e9)
    weights = iter([{"A": 0.5}, {"B": 0.5}])
    monkeypatch.setattr("ml4trading.book.target_weights", lambda *a, **k: next(weights))
    preds = panel[["period", "symbol"]].assign(prediction=0.01)
    book, pos = run_book(preds, panel, panel["period"].unique()[:-1], cfg, _liq(panel, 1e-6, adv))
    second = pos[pos["period"] == pos["period"].max()].set_index("symbol")["shares"]
    assert second.to_dict() == {"A": 70.0, "B": 30.0}
    assert book["entries_trimmed"].tolist() == [0, 1] and book["over_budget"].tolist() == [0, 0]
    gross = (second * 100.0).sum()
    assert gross <= 0.5 * book["equity_before"].iloc[1] + 100.0  # within a share of 50%


def test_rule_b_in_the_book_keeps_every_order_within_the_cap():
    # compounding, 10 users: Q = 10 x the order, at most 0.1% of $10M -> $1,000 (10 shares)
    over = {"costs.impact_compounding": True, "trader.participation_cap": 0.001}
    book, pos = _hold_book([100.0] * 4, 0.01, 10, adv=1e7, **over)
    q = 10 * (pos["shares"] - pos["prev_shares"]).abs() * pos["price"]
    assert (q <= 0.001 * 1e7 + 1e-6).all()
    assert list(pos["shares"]) == [10.0, 20.0, 30.0]
    assert book["orders_capped"].tolist() == [1, 1, 1]
    assert set(POSITION_COLUMNS) <= set(pos.columns)


def test_a_weekly_block_pays_its_impact_on_its_first_day():
    sessions = nyse_sessions()
    start = sessions.get_loc(pd.Timestamp("2021-03-01"))
    anchor = sessions[start - start % 5]
    days = sessions[sessions.get_loc(anchor) : sessions.get_loc(anchor) + 5]
    book = pd.DataFrame(
        {
            "period": [anchor],
            "session": [anchor],
            "equity_before": [10_000.0],
            "gross": [0.0],
            "spread_cost": [1.0],
            "commission": [0.0],
            "borrow": [0.0],
            "impact_cost": [4.0],
            "net": [-5.0],
            "ret": [-5e-4],
            "equity": [9_995.0],
        }
    )
    empty = pd.DataFrame(columns=POSITION_COLUMNS)
    panel = pd.DataFrame({"symbol": [], "session": [], "open_px": []})
    daily = daily_values(book, empty, 1950, panel, None)
    assert list(daily["session"]) == list(days)
    assert daily["equity"].tolist() == pytest.approx([9_995.0] * 5)
    assert daily["residual"].abs().max() == 0.0
