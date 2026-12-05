"""scripts/final/r11_3_pilot_tests.py's statistics on synthetic numbers: the exact permutation
test, the Welch and one-sample t intervals, and the backtest's h-session windows."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "final"))
import r11_3_pilot_tests as r  # noqa: E402


def test_permutation_p_extreme_split_has_the_smallest_p():
    obs, p, splits = r.permutation_p([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert (obs, splits) == (-3.0, 20)
    assert p == pytest.approx(0.10)  # the split and its mirror


def test_permutation_p_equal_groups_give_one():
    obs, p, _ = r.permutation_p([1.0, 5.0, 3.0], [5.0, 1.0, 3.0])
    assert obs == 0.0
    assert p == 1.0


def test_permutation_p_counts_float_ties_as_ties():
    # tenths are inexact in binary: the splits tied in exact arithmetic must all count
    ints = np.array([1, 2, 6, 3, 4, 5])
    want = r.permutation_p(ints[:3].astype(float), ints[3:].astype(float))[1]
    got = r.permutation_p(ints[:3] / 10, ints[3:] / 10)[1]
    assert got == want
    assert want > 0.10  # several splits tie with the observed |difference|


def test_permutation_p_unequal_sizes():
    obs, p, splits = r.permutation_p([0.0, 0.0], [1.0, 1.0, 1.0])
    assert splits == 10
    assert obs == -1.0
    assert p == pytest.approx(0.1)  # no mirror split when the sizes differ


def test_welch_matches_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(0, 1, 3), rng.normal(0.5, 3, 4)
    w = r.welch(a, b)
    ref = stats.ttest_ind(a, b, equal_var=False)
    ci = ref.confidence_interval(0.95)
    assert w["diff"] == pytest.approx(a.mean() - b.mean())
    assert (w["low"], w["high"], w["df"]) == pytest.approx((ci.low, ci.high, ref.df))


def test_welch_df_with_equal_variances_and_sizes():
    w = r.welch([0.0, 1.0, 2.0], [5.0, 6.0, 7.0])
    assert w["df"] == pytest.approx(4.0)  # 2 (n - 1)
    assert w["low"] < -5 < w["high"]


def test_t_interval_matches_scipy():
    x = np.array([-0.5, -1.3, 0.3, -2.7, -2.6, -1.5])
    t = r.t_interval(x)
    ci = stats.ttest_1samp(x, 0.0).confidence_interval(0.95)
    assert (t["mean"], t["low"], t["high"], t["n"]) == pytest.approx((x.mean(), ci.low, ci.high, 6))


def _curves(n: int) -> tuple[pd.Series, pd.Series]:
    idx = [f"2020-01-{d:02d}" for d in range(1, n + 1)]
    return pd.Series(100.0, index=idx), pd.Series(100.0, index=idx)


def test_windows_counts_and_first_sessions():
    model, voo = _curves(13)  # 13 sessions -> 7 overlapping 6-session windows
    model.iloc[8:] = 85.0  # a 15% loss inside every window that spans rows 7..8
    voo.iloc[12] = 110.0
    w = r.windows(model, voo, 6, loss=-0.10, trail=-0.20).set_index("windows")
    over = w.loc["overlapping"]
    assert over["n"] == 7
    assert over["first_window"] == "2020-01-02..2020-01-07"  # rows 1..6, open to open
    # r6 at rows 8..12 has the loss (row 12 also trails VOO's +10% by 25 pp)
    assert (over["k_loss"], over["k_trail"]) == (5, 1)
    assert over["share_loss"] == pytest.approx(5 / 7)
    first = w.loc["non-overlapping, offset 0"]  # rows 6 and 12
    assert (first["n"], first["k_loss"], first["k_trail"]) == (2, 1, 1)
    last = w.loc["non-overlapping, offset 5"]  # row 11 only
    assert (last["n"], last["first_window"], last["k_loss"]) == (1, "2020-01-07..2020-01-12", 1)
    assert len(w) == 7


def test_windows_need_the_same_sessions():
    model, voo = _curves(13)
    with pytest.raises(ValueError):
        r.windows(model, voo.iloc[1:], 6, -0.1, -0.1)
