"""scripts/final/r11_1_test_intervals.py's bootstrap statistics on synthetic returns: each draw's
net Sharpe and final $, a session without an account value, and the two-sided p-value
(``common.p_two_sided``)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from ml4trading.metrics import sharpe

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "final"))
import r11_1_test_intervals as r11  # noqa: E402
from common import p_text, p_two_sided  # noqa: E402


def _returns(n: int = 300, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0005, 0.01, n)


def test_draw_stats_on_the_path_are_the_point_estimates():
    r = _returns()
    s, end = r11.draw_stats(r, np.arange(len(r))[None, :], 20_000.0)
    assert s[0] == pytest.approx(sharpe(r), abs=1e-12)
    assert end[0] == pytest.approx(20_000.0 * np.prod(1 + r), rel=1e-12)


def test_draw_stats_per_draw():
    r = _returns(50)
    idx = np.random.default_rng(2).integers(0, len(r), size=(7, len(r)))
    s, end = r11.draw_stats(r, idx, 100.0)
    assert s.shape == end.shape == (7,)
    for i in range(7):
        assert s[i] == pytest.approx(sharpe(r[idx[i]]), abs=1e-12)
        assert end[i] == pytest.approx(100.0 * np.prod(1 + r[idx[i]]), rel=1e-12)


def test_a_session_without_a_value_is_left_out():
    r = _returns(40)
    gaps = r.copy()
    gaps[[0, 17, 39]] = np.nan
    idx = np.random.default_rng(3).integers(0, len(r), size=(5, len(r)))
    s, end = r11.draw_stats(gaps, idx, 1.0)
    for i in range(5):
        kept = gaps[idx[i]][~np.isnan(gaps[idx[i]])]
        assert s[i] == pytest.approx(sharpe(kept), abs=1e-12)
        assert end[i] == pytest.approx(np.prod(1 + kept), rel=1e-12)


def test_no_spread_has_sharpe_zero():
    r = np.full(8, 0.25)  # exact in binary, so its std is exactly 0
    assert sharpe(r) == 0.0
    s, end = r11.draw_stats(r, np.zeros((1, 8), dtype=int), 1.0)
    assert s[0] == 0.0
    assert end[0] == 1.25**8


def test_p_two_sided():
    assert p_two_sided(np.array([0.1, 0.2, 0.3, 0.4])) == 0.0
    assert p_two_sided(np.array([-0.1, -0.2])) == 0.0
    assert p_two_sided(np.array([-1.0, 1.0, 2.0, 3.0])) == 0.5
    assert p_two_sided(np.array([-1.0, -2.0, 1.0, 2.0])) == 1.0
    assert p_two_sided(np.array([0.0, 1.0, 2.0, 3.0])) == 0.5  # a zero counts on both sides
    assert p_text(0.0) == "< 0.0002"
    assert p_text(0.0336) == "0.0336"


def test_summary_excludes_zero_with_its_p():
    d = np.random.default_rng(4).normal(1.0, 0.3, 10_000)
    out = r11.summary(1.0, d)
    assert out["excludes_zero"] and out["ci_lo"] > 0 and out["p_value"] < 0.05
    out = r11.summary(0.0, d - 1.0)
    assert not out["excludes_zero"] and out["p_value"] > 0.05
