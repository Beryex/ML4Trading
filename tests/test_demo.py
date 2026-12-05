"""scripts/final/demo.py on the synthetic dataset: the date's fold and model source, the inputs
built from the bars before the date's open, and the rebuilt predictions against the walk-forward's
own."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml4trading import config
from ml4trading.config import TIMEZONE
from ml4trading.data import all_symbols, load_bars, load_dividends
from ml4trading.models import get_model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "final"))
import demo  # noqa: E402

FIT = (pd.Timestamp("2021-03-01"), pd.Timestamp("2021-09-24"))
OCTOBER = (pd.Timestamp("2021-10-01"), pd.Timestamp("2021-10-29"))
DAY = pd.Timestamp("2021-10-12")


def test_fold_name():
    assert demo.fold_name(pd.Timestamp("2020-01-02")) == "F2020-01"
    assert demo.fold_name(pd.Timestamp("2026-08-31")) == "F2026-08"
    assert demo.fold_name(pd.Timestamp("2026-11-30")) == "F2026-11"


def _fold(run: Path, fold: str) -> None:
    (run / "folds" / fold / "model").mkdir(parents=True)


def test_model_source(tmp_path):
    frozen, live = tmp_path / "v29", tmp_path / "live"
    _fold(frozen, "F2026-08")
    _fold(live / "v29_2026-11-19", "F2026-11")
    _fold(live / "v29_2026-11-27", "F2026-11")
    src = demo.model_source(pd.Timestamp("2026-08-27"), frozen, live)
    assert (src.run, src.fold, src.live) == (frozen, "F2026-08", False)
    # the live run of the day itself, else the month's latest
    assert demo.model_source(pd.Timestamp("2026-11-19"), frozen, live).run.name == "v29_2026-11-19"
    assert demo.model_source(pd.Timestamp("2026-11-24"), frozen, live).run.name == "v29_2026-11-27"
    with pytest.raises(SystemExit, match="no saved model for F2026-09"):
        demo.model_source(pd.Timestamp("2026-09-15"), frozen, live)


def test_the_inputs_end_before_the_open(data_dir):
    symbols, day = all_symbols(data_dir), pd.Timestamp("2021-06-15")
    bars, divs, closes, info = demo.session_inputs(data_dir, symbols, day)
    open_ts = pd.Timestamp(f"{day.date()} 09:30", tz=TIMEZONE)
    on_day = bars[bars["ts"] >= open_ts]
    # one placeholder per symbol, at the open, priced at the symbol's last close before D
    assert sorted(on_day["symbol"]) == sorted(symbols)
    assert (on_day["ts"] == open_ts).all()
    real = load_bars(data_dir, symbols, end=day)
    last = real.groupby("symbol")["close"].last()
    for col in ("open", "high", "low", "close"):
        assert (on_day.set_index("symbol")[col] == last.loc[on_day["symbol"]].to_numpy()).all()
    assert closes == last.to_dict()
    pd.testing.assert_frame_equal(bars[bars["ts"] < open_ts].reset_index(drop=True), real)
    assert sorted(pd.to_datetime(divs["ex_date"]).dt.strftime("%m-%d")) == ["03-26", "05-10"]
    assert info["rows_rule"].endswith("(walk-forward)") and info["rows"] == len(symbols)


def test_the_session_after_the_data(data_dir):
    symbols = all_symbols(data_dir)
    *_, info = demo.session_inputs(data_dir, symbols, pd.Timestamp("2022-01-03"))
    assert info["rows_rule"] == "the symbols trading on 2021-12-31 (recommend.py)"
    with pytest.raises(SystemExit, match="not the next session"):
        demo.session_inputs(data_dir, symbols, pd.Timestamp("2022-01-04"))


def test_the_rebuilt_predictions_are_the_walk_forwards(data_dir):
    """The fold's predictions of D from frames over the whole data (the walk-forward) and from
    the demo's inputs (bars before D's open, placeholders on D) agree to rounding."""
    params = {
        "model.alpha_ratio": 0.01,
        "model.risk_adjust": "vol",
        "model.extra_features": True,
        "model.feature_set": "no_market_calendar_slow",
    }
    model = get_model("linear")(**config.resolve("linear", params).model)
    pool = model.symbol_pool(all_symbols(data_dir))
    loaded = model.loaded_symbols(pool)
    full = model.build_frames(
        load_bars(data_dir, loaded), load_dividends(data_dir, loaded), 390, pool
    )
    result = model.fit_predict_fold(full, FIT, OCTOBER)
    want = result.predictions[result.predictions["period"] == DAY].reset_index(drop=True)
    bars, divs, _, _ = demo.session_inputs(data_dir, loaded, DAY)
    got = demo.predict_day(model, result.artifact, model.build_frames(bars, divs, 390, pool), DAY)
    assert len(want) == len(pool) and list(got["symbol"]) == list(want["symbol"])
    assert np.abs(got["prediction"] - want["prediction"]).max() <= demo.TOL
    assert want["prediction"].std() > 0


def test_recommendation_rows():
    rows = demo.recommendation_rows(
        pd.Timestamp("2026-08-27"),
        {"AAA": 0.3, "BBB": -0.5, "CCC": 0.2},
        {"AAA": 6, "BBB": -12},
        {"AAA": 0.00123, "BBB": -0.004567, "CCC": 0.0001},
        {"AAA": 100.0, "BBB": 80.0, "CCC": 5000.0},
        20000.0,
    )
    assert [r["symbol"] for r in rows] == ["BBB", "AAA", "CCC"]
    assert rows[0] == {
        "date": "2026-08-27",
        "symbol": "BBB",
        "side": "SHORT",
        "weight": -0.5,
        "dollars": -10000.0,
        "shares": -12,
        "ref_price_prev_close": 80.0,
        "pred_return_bp": -45.7,
    }
    assert rows[2]["shares"] == 0  # a weight the sizing could not buy a share of stays listed


def test_compare_books():
    c = demo.compare_books({"AAA": 5, "BBB": -3, "CCC": 0}, {"AAA": 50, "BBB": 7, "DDD": 2})
    assert c == {
        "same_names_and_sides": False,
        "only_demo": [],
        "only_other": ["DDD"],
        "opposite_side": ["BBB"],
    }
    assert demo.compare_books({"AAA": 1}, {"AAA": 9})["same_names_and_sides"]
