"""The field pilot's early-close check (scripts/field_eval/session_check.py)."""

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "field_eval" / "session_check.py"
_spec = importlib.util.spec_from_file_location("field_eval_session_check", _PATH)
sc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sc)

TZ = "America/New_York"


def _bars(day: str, n: int, premarket: bool = False) -> pd.DataFrame:
    ts = pd.date_range(f"{day} 09:30", periods=n, freq="30min", tz=TZ)
    if premarket:
        ts = ts.append(pd.DatetimeIndex([pd.Timestamp(f"{day} 08:00", tz=TZ)]))
    return pd.DataFrame({"ts": ts.astype(f"datetime64[us, {TZ}]"), "close": 1.0})


def _data(tmp_path: Path, per_symbol: dict[str, list[tuple[str, int]]]) -> Path:
    (tmp_path / "bars_30min").mkdir()
    for sym, days in per_symbol.items():
        frame = pd.concat([_bars(d, n, premarket=True) for d, n in days], ignore_index=True)
        frame.sort_values("ts").to_parquet(tmp_path / "bars_30min" / f"{sym}.parquet")
    return tmp_path


def _two_sessions(tmp_path: Path) -> Path:
    # 27 Nov 2026 closed at 13:00 (7 bars); 30 Nov was a full session; CQP misses two bars
    return _data(
        tmp_path,
        {
            "VOO": [("2026-11-25", 13), ("2026-11-27", 7), ("2026-11-30", 13)],
            "AAA": [("2026-11-25", 13), ("2026-11-27", 7), ("2026-11-30", 13)],
            "CQP": [("2026-11-25", 13), ("2026-11-27", 5), ("2026-11-30", 11)],
        },
    )


def _close(hour: int):
    return pd.Timestamp(f"2026-11-27 {hour}:00", tz=TZ)


def test_check_flags_a_median_below_thirteen():
    counts = pd.Series({"VOO": 7, "AAA": 7, "CQP": 5})
    facts = sc.check(pd.Timestamp("2026-11-27"), counts, _close(13))
    assert facts["early_close"] and facts["median_bars"] == 7 and facts["voo_bars"] == 7
    assert facts["calendar_agrees"] and facts["nyse_close"] == "13:00"
    lines = sc.report(facts)
    assert sum(line.startswith("WARNING") for line in lines) == 1
    assert "2026-11-27 closed early (7 of 13 bars)" in lines[-1]


def test_check_one_thin_name_does_not_warn():
    counts = pd.Series({"VOO": 13, "AAA": 13, "CQP": 11})
    facts = sc.check(pd.Timestamp("2026-11-30"), counts, _close(16))
    assert not facts["early_close"] and facts["calendar_agrees"]
    assert not any(line.startswith("WARNING") for line in sc.report(facts))


def test_check_warns_when_bars_and_calendar_disagree():
    counts = pd.Series({"VOO": 9, "AAA": 9})  # a pull before a full session's close
    facts = sc.check(pd.Timestamp("2026-11-30"), counts, _close(16))
    assert facts["early_close"] and not facts["calendar_agrees"]
    assert sum(line.startswith("WARNING") for line in sc.report(facts)) == 2


def test_bar_counts_read_the_regular_session_of_the_last_day(tmp_path):
    data = _two_sessions(tmp_path)
    session, counts, last, previous = sc.bar_counts(data)
    assert session == last == pd.Timestamp("2026-11-30")
    assert counts.to_dict() == {"AAA": 13, "CQP": 11, "VOO": 13}
    assert previous == (pd.Timestamp("2026-11-27"), 3)
    session, counts, last, previous = sc.bar_counts(data, "2026-11-27")
    assert session == pd.Timestamp("2026-11-27") and last == pd.Timestamp("2026-11-30")
    assert counts.to_dict() == {"AAA": 7, "CQP": 5, "VOO": 7}
    assert previous == (pd.Timestamp("2026-11-25"), 3)
    assert sc.bar_counts(data, "2026-11-25")[3] == (None, 0)


def test_check_warns_when_far_fewer_symbols_have_bars_than_on_the_previous_session():
    prev = pd.Timestamp("2026-11-27")
    nine = pd.Series(13, index=[f"S{i}" for i in range(9)])
    facts = sc.check(pd.Timestamp("2026-11-30"), nine, _close(16), (prev, 10))
    assert not facts["few_symbols"]  # 9 of 10: not below 90 %
    assert not any(line.startswith("WARNING") for line in sc.report(facts))
    facts = sc.check(pd.Timestamp("2026-11-30"), nine.iloc[:8], _close(16), (prev, 10))
    assert facts["few_symbols"] and facts["calendar_agrees"] and not facts["early_close"]
    lines = sc.report(facts)
    assert sum(line.startswith("WARNING") for line in lines) == 1
    assert lines[-1] == (
        "WARNING: only 8 symbols have bars on 2026-11-30 vs 10 on the previous session "
        "(2026-11-27): check the extend log."
    )
    assert not sc.check(pd.Timestamp("2026-11-30"), nine, _close(16))["few_symbols"]


def _main(monkeypatch, capsys, *args) -> str:
    monkeypatch.setattr(sys, "argv", ["session_check.py", *args])
    sc.main()
    return capsys.readouterr().out


def test_main_warns_on_the_half_session_only(tmp_path, monkeypatch, capsys):
    (tmp_path / "d").mkdir()
    data = _two_sessions(tmp_path / "d")
    (data / "live_extension.json").write_text(
        json.dumps(
            {
                "dividends": {
                    "appended": 275,
                    "latest_appended_ex_date": "2026-11-27",
                    "in_dataset": 123,
                    "ex_on_or_before_dataset_end": 4,
                    "ex_after_pull_end": 60,
                    "query": {"widened": True},
                }
            }
        )
    )
    summary = tmp_path / "summary.txt"
    half = _main(monkeypatch, capsys, "--data-dir", str(data), "--session", "2026-11-27")
    assert "WARNING: 2026-11-27 closed early (7 of 13 bars)" in half
    assert "data last session: 2026-11-30 (Mon)\nsession checked: 2026-11-27 (Fri)" in half
    assert "NYSE close 13:00" in half
    full = _main(monkeypatch, capsys, "--data-dir", str(data), "--summary", str(summary))
    assert "WARNING" not in full and "early close: no" in full
    text = summary.read_text()
    assert "data last session: 2026-11-30 (Mon)" in text
    assert "dividends: 275 appended (latest ex-date 2026-11-27); dropped 123" in text
    assert "64 out of range; query widened" in text
    # CQP's 30 Nov bars missing: 2 symbols have bars on it against 3 on 27 Nov
    _bars("2026-11-27", 5).to_parquet(data / "bars_30min" / "CQP.parquet")
    thin = _main(monkeypatch, capsys, "--data-dir", str(data))
    assert "WARNING: only 2 symbols have bars on 2026-11-30 vs 3 on the previous session" in thin
    assert "early close: no" in thin and "dividends: 275 appended" in thin
