"""scripts/final/p0_3_pilot.py's send times on a synthetic pilot folder (made-up sessions and
times): the inbox's time to the second where it agrees with the operator's minute, the
operator's where they conflict (a padded session date included), and NOTES.txt's approximate
time for a session in neither file."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "final"))
import p0_3_pilot as p03  # noqa: E402


def test_send_times_sources_and_conflict(tmp_path):
    (tmp_path / "email_sent_at.csv").write_text(
        "date,sent_at_et\n"
        "2030-03-05,2030-03-04 20:12:41\n"  # in the operator's minute, 20:12: agrees
        "2030-03-06,2030-03-05 19:48:09\n"  # a minute after the operator's 19:47: agrees
        "2030-03-07,2030-03-06 22:31:55\n"  # 26 minutes from the operator's 22:05: conflict
        " 2030-03-12 ,2030-03-11 21:20:30\n"  # padded; 18 minutes from 21:02: conflict
        "2030-03-13,2030-03-12 18:30:00\n"  # no operator row: kept
    )
    (tmp_path / "sent_times.csv").write_text(
        "trade_date,sent_at_et\n"
        "2030-03-05,2030-03-04 20:12\n"
        "2030-03-06,2030-03-05 19:47\n"
        "2030-03-07 ,2030-03-06 22:05\n"
        "2030-03-08,2030-03-07 23:14\n"
        "2030-03-12,2030-03-11 21:02\n"
    )
    (tmp_path / "NOTES.txt").write_text(
        "2030-03-08 ~21:40 ET: Day 5 (Mon 3/11) emails sent.\n"
        "2030-03-07 23:1x ET: Day 4 (Fri 3/8) emails sent.\n"  # the operator's file wins
    )
    sent, rejected = p03.send_times(tmp_path)
    ts = pd.Timestamp
    assert sent == {
        "2030-03-05": (ts("2030-03-04 20:12:41"), p03.EXACT),
        "2030-03-06": (ts("2030-03-05 19:48:09"), p03.EXACT),
        "2030-03-07": (ts("2030-03-06 22:05"), p03.OPERATOR),
        "2030-03-08": (ts("2030-03-07 23:14"), p03.OPERATOR),
        "2030-03-11": (ts("2030-03-08 21:40"), p03.NOTED),
        "2030-03-12": (ts("2030-03-11 21:02"), p03.OPERATOR),
        "2030-03-13": (ts("2030-03-12 18:30:00"), p03.EXACT),
    }
    assert rejected == {
        "2030-03-07": ts("2030-03-06 22:31:55"),
        "2030-03-12": ts("2030-03-11 21:20:30"),
    }


def test_send_times_without_the_operator_file(tmp_path):
    (tmp_path / "email_sent_at.csv").write_text("date,sent_at_et\n2030-03-05,2030-03-04 20:12:41\n")
    sent, rejected = p03.send_times(tmp_path)
    assert sent == {"2030-03-05": (pd.Timestamp("2030-03-04 20:12:41"), p03.EXACT)}
    assert rejected == {}
