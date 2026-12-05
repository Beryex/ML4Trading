"""scripts/final/r11_2_val_intervals.py's pure helpers on synthetic fold scores: the two-sided
bootstrap p of a fold mean (``common.p_two_sided`` of ``common.boot_means``), its display, the
non-overlapping windows a span holds, and the intervals row."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "final"))
import r11_2_val_intervals as r  # noqa: E402
from common import BLOCK, DRAWS, boot_ci, boot_means, p_text, p_two_sided  # noqa: E402


def _folds(mean: float, seed: int = 0, n: int = 80) -> np.ndarray:
    return np.random.default_rng(seed).normal(mean, 1.0, n)


def boot_p(d, block: int | None = BLOCK) -> float:
    return p_two_sided(boot_means(d, block))


def test_p_is_zero_when_every_draw_is_on_one_side_and_one_at_zero():
    assert boot_p(np.full(80, 0.3)) == 0.0
    assert boot_p(np.full(80, -0.3)) == 0.0
    assert boot_p(np.zeros(80)) == 1.0  # every draw is both <= 0 and >= 0


def test_p_is_symmetric_in_the_sign_of_the_difference():
    d = _folds(0.1, seed=1)
    assert boot_p(d) == boot_p(-d)
    assert boot_p(d, None) == boot_p(-d, None)


@pytest.mark.parametrize("mean", [-0.6, -0.2, 0.0, 0.25, 0.5])
def test_p_agrees_with_the_interval_of_the_same_draws(mean):
    d = _folds(mean, seed=2)
    lo, hi = boot_ci(d, BLOCK)
    p = boot_p(d)
    assert 0.0 <= p <= 1.0
    assert (lo > 0 or hi < 0) == (p < 0.05)


def test_p_text():
    assert p_text(0.0) == f"< {2 / DRAWS:g}" == "< 0.0002"
    assert p_text(0.01234) == "0.0123"
    assert p_text(1.0) == "1.0000"


def test_spanned_windows():
    assert r.spanned_windows("2019-01-01", "2019-12-31") == (12, 1)
    assert r.spanned_windows("2019-01-01", "2026-07-31") == (91, 7)
    assert r.spanned_windows("2019-01-01", "2020-11-30") == (23, 1)
    assert r.spanned_windows("2019-02-01", "2021-01-31") == (24, 2)


def test_intervals_pairs_the_difference_on_the_same_draws():
    x, base = _folds(0.8, seed=3), _folds(0.5, seed=4)
    row = r.intervals(x, base)
    assert row["n_folds"] == 80
    assert row["val_mean"] == pytest.approx(x.mean())
    assert (row["val_ci_lo"], row["val_ci_hi"]) == boot_ci(x, BLOCK)
    assert (row["diff_ci_lo"], row["diff_ci_hi"]) == boot_ci(x - base, BLOCK)
    assert row["diff_vs_voo"] == pytest.approx(x.mean() - base.mean())
    assert row["share_folds_above_voo"] == pytest.approx(np.mean(x > base))
    assert row["diff_excludes_zero"] == (row["diff_ci_lo"] > 0 or row["diff_ci_hi"] < 0)
    assert row["p_display"] == p_text(row["p_two_sided"])
    assert "diff_vs_voo" not in r.intervals(x)


def test_a_constant_shift_moves_the_interval_by_the_shift():
    base = _folds(0.0, seed=5)
    row = r.intervals(base + 0.4, base)
    assert row["diff_ci_lo"] == pytest.approx(0.4) and row["diff_ci_hi"] == pytest.approx(0.4)
    assert row["p_display"] == "< 0.0002" and row["diff_excludes_zero"]
    lo, hi = boot_ci(base, BLOCK)
    assert row["val_ci_lo"] == pytest.approx(lo + 0.4)
    assert row["val_ci_hi"] == pytest.approx(hi + 0.4)
