"""scripts/final/r8_data_counts.py's per-symbol counts on synthetic bars."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "final"))
import r8_data_counts as r8  # noqa: E402

TZ = "America/New_York"


def bars_on(day: str, starts: list[str]) -> pd.DataFrame:
    ts = pd.DatetimeIndex([pd.Timestamp(f"{day} {s}") for s in starts]).tz_localize(TZ)
    n = len(ts)
    return pd.DataFrame(
        {
            "ts": ts,
            "open": np.full(n, 10.0),
            "high": np.full(n, 10.5),
            "low": np.full(n, 9.5),
            "close": np.full(n, 10.2),
            "volume": np.full(n, 100.0),
        }
    )


FULL = [f"{h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 30) if (h, m) >= (9, 30)]
HALF = FULL[:7]  # 09:30 .. 12:30


def test_expected_bars_knows_early_closes():
    cal = r8.expected_bars("2026-11-23", "2026-11-30")
    assert cal.to_dict() == {
        pd.Timestamp("2026-11-23"): 13,
        pd.Timestamp("2026-11-24"): 13,
        pd.Timestamp("2026-11-25"): 13,
        pd.Timestamp("2026-11-27"): 7,  # the day after Thanksgiving; 26 Nov is closed
        pd.Timestamp("2026-11-30"): 13,
    }
    assert len(FULL) == 13


def test_coverage_counts_gaps_short_and_extra_sessions():
    cal = r8.expected_bars("2026-11-23", "2026-11-30")
    bars = pd.concat(
        [
            bars_on("2026-11-23", FULL),
            bars_on("2026-11-24", FULL[:10]),  # 3 bars missing
            # 25 Nov: no bar at all
            bars_on("2026-11-27", HALF + ["13:00"]),  # one bar after the early close
            bars_on("2026-11-30", FULL + ["15:45"]),  # one start off the grid
        ],
        ignore_index=True,
    )
    c = r8.coverage(bars["ts"], cal)
    assert c["bars"] == 13 + 10 + 8 + 14
    assert (c["first"], c["last"]) == (pd.Timestamp("2026-11-23"), pd.Timestamp("2026-11-30"))
    assert c["sessions"] == 4 and c["missing_sessions"] == 1
    assert (c["short_sessions"], c["missing_bars"]) == (1, 3)
    assert (c["extra_sessions"], c["extra_bars"]) == (2, 2)
    assert c["off_grid_bars"] == 1 and c["off_calendar_sessions"] == 0
    assert c["duplicate_bars"] == 0


def test_coverage_of_no_bars():
    cal = r8.expected_bars("2026-11-23", "2026-11-30")
    c = r8.coverage(bars_on("2026-11-23", [])["ts"], cal)
    assert c["bars"] == c["sessions"] == c["missing_sessions"] == c["missing_bars"] == 0
    assert pd.isna(c["first"]) and pd.isna(c["last"])


def test_coverage_counts_a_weekend_bar_and_a_duplicate():
    cal = r8.expected_bars("2026-11-23", "2026-11-30")
    bars = pd.concat([bars_on("2026-11-23", FULL + ["09:30"]), bars_on("2026-11-28", ["09:30"])])
    c = r8.coverage(bars["ts"], cal)
    assert c["off_calendar_sessions"] == 1 and c["duplicate_bars"] == 1


def test_integrity():
    b = bars_on("2026-11-23", FULL[:5])
    b.loc[0, "volume"] = 0.0
    b.loc[1, "high"] = 9.0  # below the open and the close
    b.loc[2, "low"] = 10.4  # above the open
    b.loc[3, "close"] = np.nan
    b.loc[4, ["open", "high", "low", "close"]] = 0.0  # consistent, but no price
    assert r8.integrity(b) == {
        "bars_with_missing_value": 1,
        "bars_with_price_at_or_below_zero": 1,
        "bars_with_zero_volume": 1,
        "bars_with_inconsistent_ohlc": 2,
    }
    assert set(r8.integrity(bars_on("2026-11-23", FULL)).values()) == {0}


def test_pull_revisions():
    a = bars_on("2026-11-30", FULL[:3])
    b = a.copy()
    b.loc[2, "volume"] = 150.0  # a late-reported trade
    b = pd.concat([b, bars_on("2026-11-30", ["11:00"])], ignore_index=True)
    got = r8.pull_revisions(a, b)
    assert (got["bars_in_both"], got["only_earlier"], got["only_later"]) == (3, 0, 1)
    assert got["changed_volume"] == 1 and got["changed_close"] == 0
    assert got["changed_ts"] == [a.loc[2, "ts"]]
    assert got["volume_rel_change"] == pytest.approx([0.5])


def test_rescale():
    b = bars_on("2026-11-23", FULL[:2])
    out = r8.rescale(b, 0.125)
    assert (out["close"] == b["close"] * 0.125).all() and (out["volume"] == b["volume"] * 8).all()
    assert (b["close"] == 10.2).all()  # the input is left alone
