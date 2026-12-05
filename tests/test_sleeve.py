"""``run_book``'s static-mix sleeve (``Sleeve``): off by default, fraction 0 is the model's book
alone, fraction 1 the sleeve's symbol held alone, and in between each part is sized as an
account of its own share of the budget."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from ml4trading import config
from ml4trading.book import Sleeve, run_book
from ml4trading.pipeline import score_book

N_DAYS = 30


def _panel(symbols=("AAA", "BBB", "CCC", "VOO")) -> pd.DataFrame:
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
                    "open_px": opens,
                    "exit_px": exit_px,
                    "div_ret": 0.002 if sym == "VOO" else 0.0,
                    "y": exit_px / opens - 1,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _preds(panel: pd.DataFrame) -> pd.DataFrame:
    """The model's predictions: every name but the sleeve's."""
    rng = np.random.default_rng(1)
    model = panel[panel["symbol"] != "VOO"][["period", "symbol"]]
    return model.assign(prediction=rng.normal(0, 0.02, len(model)))


def _cfg():
    return config.resolve("linear", {"capital": 20_000.0})


def _hold(cfg):
    """The sleeve's trader: one name, no 70% per-name cap (buy-and-hold VOO's)."""
    return replace(cfg.trader, number_of_symbols_to_buy=1, max_symbol_weight=1.0)


def _periods(panel):
    return sorted(panel["period"].unique())[:-1]  # the last period has no exit


def test_no_sleeve_and_fraction_zero_are_the_book_as_before():
    panel = _panel()
    preds, cfg, periods = _preds(panel), _cfg(), _periods(panel)
    want_book, want_pos = run_book(preds, panel, periods, cfg)
    for sleeve in (None, Sleeve("VOO", 0.0, _hold(cfg))):
        book, pos = run_book(preds, panel, periods, cfg, sleeve=sleeve)
        pd.testing.assert_frame_equal(book, want_book, check_exact=True)
        pd.testing.assert_frame_equal(pos, want_pos, check_exact=True)
    assert "VOO" not in set(want_pos["symbol"])


def test_fraction_one_is_the_symbol_bought_and_held():
    """Exactly the single-ETF book: VOO predicted at +1% every period under the sleeve's
    trader, the model's names never held."""
    panel = _panel()
    cfg, periods = _cfg(), _periods(panel)
    voo = panel[panel["symbol"] == "VOO"][["period", "symbol"]].assign(prediction=0.01)
    want_book, want_pos = run_book(voo, panel, periods, replace(cfg, trader=_hold(cfg)))
    sleeve = Sleeve("VOO", 1.0, _hold(cfg))
    book, pos = run_book(_preds(panel), panel, periods, cfg, sleeve=sleeve)
    pd.testing.assert_frame_equal(book, want_book, check_exact=True)
    pd.testing.assert_frame_equal(pos, want_pos, check_exact=True)
    assert set(pos["symbol"]) == {"VOO"}


@pytest.mark.parametrize("fraction", [0.3, 0.8])
def test_each_part_is_sized_on_its_share_of_the_budget(fraction):
    panel = _panel()
    preds, cfg, periods = _preds(panel), _cfg(), _periods(panel)
    book, pos = run_book(preds, panel, periods, cfg, sleeve=Sleeve("VOO", fraction, _hold(cfg)))
    held = pos[pos["shares"] != 0].assign(value=lambda d: (d["shares"] * d["price"]).abs())
    budget = book.set_index("period")["equity_before"]
    voo = held[held["symbol"] == "VOO"].set_index("period")
    model = held[held["symbol"] != "VOO"].groupby("period")["value"].sum()
    assert voo.index.equals(pd.DatetimeIndex(periods))  # held every period
    # whole shares and the sizing friction keep VOO within about a share of its target ...
    target = fraction * budget.loc[voo.index]
    assert (abs(voo["value"] - target) <= 1.5 * voo["price"]).all()
    # ... above the 70% per-name cap of the model's trader when the fraction is
    if fraction > cfg.trader.max_symbol_weight:
        assert (voo["value"] > cfg.trader.max_symbol_weight * budget.loc[voo.index]).any()
    # the model's names never exceed their part, nor one name 70% of it
    assert (model <= (1 - fraction) * budget.loc[model.index] + 1e-6).all()
    top = held[held["symbol"] != "VOO"].groupby("period")["value"].max()
    assert (top <= 0.7 * (1 - fraction) * budget.loc[top.index] + 1e-6).all()
    # costs and P&L are booked the usual way: equity moves by the period's net only
    assert np.allclose(book["equity"] - book["equity_before"], book["net"])


def test_the_sleeve_is_off_by_default_in_score_book():
    panel = _panel()
    preds, cfg, periods = _preds(panel), _cfg(), _periods(panel)
    want = run_book(preds, panel, periods, cfg)
    got = score_book(preds, panel, periods, cfg)
    pd.testing.assert_frame_equal(got[0], want[0], check_exact=True)
    mixed = score_book(preds, panel, periods, cfg, sleeve=Sleeve("VOO", 0.5, _hold(cfg)))
    assert (mixed[1]["symbol"] == "VOO").any()


def test_a_sleeve_refuses_what_it_cannot_book():
    panel = _panel()
    cfg, periods = _cfg(), _periods(panel)
    hold = _hold(cfg)
    with pytest.raises(ValueError, match="outside"):
        Sleeve("VOO", 1.2, hold)
    everything = panel[["period", "symbol"]].assign(prediction=0.01)
    with pytest.raises(ValueError, match="already hold"):
        run_book(everything, panel, periods, cfg, sleeve=Sleeve("VOO", 0.5, hold))
    liq = pd.DataFrame(columns=["session", "symbol", "sigma", "adv"])
    with pytest.raises(ValueError, match="price impact"):
        run_book(_preds(panel), panel, periods, cfg, liquidity=liq, sleeve=Sleeve("VOO", 0.5, hold))
