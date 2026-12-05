"""scripts/final/r6_power.py's formulas and 60-session windows on synthetic inputs."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "final"))
import r6_power as r6  # noqa: E402

Z = r6.z_power()


def test_z_power():
    assert Z == pytest.approx(1.959964 + 0.841621, abs=1e-6)


def test_users_per_group_and_mde_invert():
    n = r6.users_per_group(17.5, 5.0, Z)
    assert n == pytest.approx(192.2976, abs=1e-4)
    assert r6.mde(n, 17.5, Z) == pytest.approx(5.0)
    assert r6.mde(1_333, 17.5, Z) == pytest.approx(1.8991, abs=1e-4)


def test_calendar_sessions():
    assert r6.calendar_sessions(1.0, 2.0, 2.0) == pytest.approx(16.0)
    # a mean twice as large needs a quarter of the sessions
    assert r6.calendar_sessions(2.0, 2.0, Z) == pytest.approx(r6.calendar_sessions(1.0, 2.0, Z) / 4)


def test_window_ids():
    shorter = r6.window_ids(130, 60, "first session, last window shorter")
    assert list(np.bincount(shorter)) == [60, 60, 10]
    dropped = r6.window_ids(130, 60, "first session, remainder dropped")
    assert (dropped[:120] == np.repeat([0, 1], 60)).all() and (dropped[120:] == -1).all()
    from_end = r6.window_ids(130, 60, "last session, remainder dropped")
    assert (from_end[:10] == -1).all() and (from_end[10:] == np.repeat([0, 1], 60)).all()
    with pytest.raises(ValueError):
        r6.window_ids(10, 5, "no such scheme")


def test_window_excess_kinds():
    r = np.array([0.01, 0.01, 0.02, 0.0])
    v = np.array([0.0, 0.0, 0.01, 0.01])
    ids = np.array([0, 0, 1, -1])  # the last session is left out
    got = {k: r6.window_excess(r, v, ids, k) for k in r6.KINDS}
    assert got["compounded difference"] == pytest.approx([1.01**2 - 1, 0.01])
    assert got["sum of daily excess"] == pytest.approx([0.02, 0.01])
    assert got["compounded daily excess"] == pytest.approx([1.01**2 - 1, 0.01])
    assert got["relative"] == pytest.approx([1.01**2 - 1, 1.02 / 1.01 - 1])
    assert got["log difference"] == pytest.approx([2 * np.log(1.01), np.log(1.02 / 1.01)])
    with pytest.raises(ValueError):
        r6.window_excess(r, v, ids, "no such kind")


def test_reproduces_at_quoted_decimals():
    assert r6.reproduces(8.2305, "daily_mean_bp")
    assert not r6.reproduces(8.33, "daily_mean_bp")
    assert r6.reproduces(6_089.3, "calendar_sessions")  # "about 6,100"
    assert not r6.reproduces(5_958.4, "calendar_sessions")
    assert r6.reproduces(192.3, "users_per_group")


def test_adherence_table():
    t = r6.adherence_table({"half": 0.5, "full": 1.0}, 6_000.0, Z).set_index("adherence")
    half, full = t.loc["half"], t.loc["full"]
    assert half["itt_effect_points"] == pytest.approx(2.5)
    assert half["users_per_group"] == pytest.approx(4 * full["users_per_group"])
    assert half["users_per_group_192_over_a2"] == pytest.approx(768.0)
    assert half["users_per_group_rounded_up"] == 770 and full["users_per_group_rounded_up"] == 193
    assert half["mde_itt_points_at_1333"] == pytest.approx(full["mde_itt_points_at_1333"])
    assert half["mde_delta_points_at_1333"] == pytest.approx(2 * full["mde_delta_points_at_1333"])
    assert half["calendar_sessions_delta_units"] == full["calendar_sessions_delta_units"] == 6_000
    assert half["calendar_sessions_if_noise_unscaled"] == pytest.approx(24_000.0)
