"""``run_book``'s per-period trader override (``traders``): off by default, and a listed period
traded under its own trader -- fewer names in one month, or a benchmark sleeve at full weight."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ml4trading import config
from ml4trading.book import run_book

N_DAYS = 12


def _panel(symbols=("AAA", "BBB", "CCC", "DDD")) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    days = pd.bdate_range("2021-01-04", periods=N_DAYS)
    frames = []
    for i, sym in enumerate(symbols):
        opens = (40.0 + 30 * i) * np.exp(np.cumsum(rng.normal(0, 0.02, N_DAYS)))
        exit_px = np.append(opens[1:], np.nan)
        frames.append(
            pd.DataFrame(
                {
                    "period": days,
                    "session": days,
                    "symbol": sym,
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
        )
    return pd.concat(frames, ignore_index=True)


def _preds(panel: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    return panel[["period", "symbol"]].assign(prediction=rng.normal(0, 0.02, len(panel)))


def _cfg():
    return config.resolve("linear", {"capital": 20_000.0})


def _periods(panel):
    return sorted(panel["period"].unique())[:-1]  # the last period has no exit


def test_no_override_is_the_book_as_before():
    panel = _panel()
    preds, cfg, periods = _preds(panel), _cfg(), _periods(panel)
    want_book, want_pos = run_book(preds, panel, periods, cfg)
    for traders in ({}, {p: cfg.trader for p in periods}):
        book, pos = run_book(preds, panel, periods, cfg, traders=traders)
        pd.testing.assert_frame_equal(book, want_book)
        pd.testing.assert_frame_equal(pos, want_pos)


def test_overriding_every_period_is_trading_under_that_trader():
    panel = _panel()
    preds, cfg, periods = _preds(panel), _cfg(), _periods(panel)
    two = replace(cfg.trader, number_of_symbols_to_buy=2)
    want_book, want_pos = run_book(preds, panel, periods, replace(cfg, trader=two))
    book, pos = run_book(preds, panel, periods, cfg, traders={p: two for p in periods})
    pd.testing.assert_frame_equal(book, want_book)
    pd.testing.assert_frame_equal(pos, want_pos)


def test_a_periods_trader_holds_from_that_period_on():
    panel = _panel()
    preds, cfg, periods = _preds(panel), _cfg(), _periods(panel)
    half = len(periods) // 2
    one = replace(cfg.trader, number_of_symbols_to_buy=1)
    three = replace(cfg.trader, number_of_symbols_to_buy=3)
    traders = {p: one if i < half else three for i, p in enumerate(periods)}
    book, _ = run_book(preds, panel, periods, cfg, traders=traders)
    first, _ = run_book(preds, panel, periods[:half], replace(cfg, trader=one))
    pd.testing.assert_frame_equal(book.iloc[:half], first)  # the past never changes
    assert (book["n_positions"].iloc[:half] <= 1).all()
    assert (book["n_positions"].iloc[half:] <= 3).all()
    assert (book["n_positions"].iloc[half:] > 1).any()


def test_a_full_weight_sleeve_pays_its_switches():
    """Model periods, then three periods held 100% in "VOO" under a single-name trader without
    the 70% per-name cap, then the model again: each switch sells one book and buys the other
    through the normal costs."""
    panel = _panel(("AAA", "BBB", "VOO"))
    periods = _periods(panel)
    sleeve = periods[4:7]
    model = _preds(panel)
    model = model[(model["symbol"] != "VOO") & ~model["period"].isin(sleeve)]
    preds = pd.concat(
        [model, pd.DataFrame({"period": sleeve, "symbol": "VOO", "prediction": 0.01})],
        ignore_index=True,
    )
    cfg = _cfg()
    hold = replace(cfg.trader, number_of_symbols_to_buy=1, max_symbol_weight=1.0)
    book, pos = run_book(preds, panel, periods, cfg, traders=dict.fromkeys(sleeve, hold))
    held = pos[pos["shares"] != 0]
    assert set(held.loc[held["period"].isin(sleeve), "symbol"]) == {"VOO"}
    assert "VOO" not in set(held.loc[~held["period"].isin(sleeve), "symbol"])
    voo = held[held["period"].isin(sleeve)].set_index("period")
    budget = book.set_index("period")["equity_before"].loc[sleeve]
    # whole shares: invested to within one share of the whole account
    assert (voo["shares"] * voo["price"] > budget - voo["price"]).all()
    on, off = pos[pos["period"] == sleeve[0]], pos[pos["period"] == periods[7]]
    sold = on[(on["symbol"] != "VOO") & (on["prev_shares"] != 0) & (on["shares"] == 0)]
    assert len(sold) and (sold["exit_spread"] > 0).all() and (sold["exit_commission"] > 0).all()
    assert on.loc[on["symbol"] == "VOO", "entry_commission"].item() > 0
    out = off[off["symbol"] == "VOO"]
    assert out["shares"].item() == 0 and out["exit_spread"].item() > 0
    # without the override the run's trader caps the same VOO book at 70%
    capped, cpos = run_book(preds, panel, periods, cfg)
    cv = cpos[(cpos["symbol"] == "VOO") & cpos["period"].isin(sleeve)].set_index("period")
    cap = 0.7 * capped.set_index("period")["equity_before"].loc[sleeve]
    assert (cv["shares"] * cv["price"] <= cap + 1e-9).all()


def test_an_impact_aware_override_needs_the_liquidity_inputs():
    panel = _panel()
    cfg, periods = _cfg(), _periods(panel)
    aware = replace(cfg.trader, impact_aware=True)
    with pytest.raises(ValueError, match="liquidity"):
        run_book(_preds(panel), panel, periods, cfg, traders={periods[3]: aware})


def test_any_datetime_like_key_names_its_period():
    """A key of another datetime type (np.datetime64, a date, a string) finds its period, and a
    key that is no period of the walk (here the panel's last session) is ignored."""
    panel = _panel()
    preds, cfg, periods = _preds(panel), _cfg(), _periods(panel)
    two = replace(cfg.trader, number_of_symbols_to_buy=2)
    listed = periods[3:8]
    want_book, want_pos = run_book(preds, panel, periods, cfg, traders=dict.fromkeys(listed, two))
    assert (want_book["n_positions"].iloc[3:8] <= 2).all()
    last = panel["period"].max()  # no period of the walk: it has no exit
    for key in (np.datetime64, lambda p: p.date(), lambda p: str(p.date())):
        traders = {key(p): two for p in [*listed, last]}
        book, pos = run_book(preds, panel, periods, cfg, traders=traders)
        pd.testing.assert_frame_equal(book, want_book)
        pd.testing.assert_frame_equal(pos, want_pos)
    with pytest.raises(ValueError, match="same period"):
        run_book(preds, panel, periods, cfg, traders={listed[0]: two, str(listed[0].date()): two})
