"""The pilot's email send-time record (scripts/field_eval/log_sent.py)."""

import importlib.util
import sys
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "field_eval" / "log_sent.py"
_spec = importlib.util.spec_from_file_location("field_eval_log_sent", _PATH)
ls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ls)


def _log(monkeypatch, pilot: Path, *args) -> None:
    monkeypatch.setattr(sys, "argv", ["log_sent.py", *args, "--pilot-dir", str(pilot)])
    ls.main()


def _rows(pilot: Path) -> list[str]:
    return (pilot / "email_sent_at.csv").read_text().splitlines()


def test_values_are_stored_normalized_and_a_rerun_replaces_the_row(tmp_path, monkeypatch):
    _log(monkeypatch, tmp_path, "2026-11-27", "2026-11-25 21:33:28")
    _log(monkeypatch, tmp_path, "2026-12-1", "2026-11-30 17:40:1")
    assert _rows(tmp_path) == [
        "date,sent_at_et",
        "2026-11-27,2026-11-25 21:33:28",
        "2026-12-01,2026-11-30 17:40:01",
    ]
    _log(monkeypatch, tmp_path, "2026-12-01", "2026-11-30 17:41:02")
    assert _rows(tmp_path)[1:] == [
        "2026-11-27,2026-11-25 21:33:28",
        "2026-12-01,2026-11-30 17:41:02",
    ]


def test_a_non_normalized_row_of_the_same_session_is_replaced(tmp_path, monkeypatch, capsys):
    (tmp_path / "email_sent_at.csv").write_text(
        "date,sent_at_et\n2026-11-27,2026-11-25 21:33:28\n2026-12-1,2026-11-30 17:40:1\n"
    )
    _log(monkeypatch, tmp_path, "2026-12-01", "2026-11-30 17:40:12")
    assert _rows(tmp_path)[1:] == [
        "2026-11-27,2026-11-25 21:33:28",
        "2026-12-01,2026-11-30 17:40:12",
    ]
    assert "(replaced 2026-11-30 17:40:01)" in capsys.readouterr().out


def test_a_send_at_or_after_the_open_is_refused(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="not before the 2026-12-01 09:30 open"):
        _log(monkeypatch, tmp_path, "2026-12-01", "2026-12-01 09:30:00")
    assert not (tmp_path / "email_sent_at.csv").exists()
