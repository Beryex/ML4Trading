"""Record when a pilot session's recommendation emails went out (pilot/email_sent_at.csv).

    python scripts/field_eval/log_sent.py 2026-12-01 "2026-11-30 17:40:12"
        [--pilot-dir results/field_eval/pilot]

The first argument is the session the emails are for (the trade date), the second the time they
were sent, US Eastern, as it shows in a recipient's inbox. The emails are sent by hand, so
nothing in the daily run sees the send; this file is the record the pilot analysis reads to
measure decision times. Rerunning a date replaces its row. The send must come before that
session's 09:30 open. The file holds the values as YYYY-MM-DD and YYYY-MM-DD HH:MM:SS
("2026-12-1" and "17:40:1" are written 2026-12-01 and 17:40:01), and an existing row whose date
is the same session written another way is replaced.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIELDS = ["date", "sent_at_et"]
DATE, TIME = "%Y-%m-%d", "%Y-%m-%d %H:%M:%S"


def normalized(value: str, fmt: str) -> str:
    """``value`` rewritten in ``fmt``; as it is if it does not parse."""
    try:
        return datetime.strptime(value, fmt).strftime(fmt)
    except (TypeError, ValueError):
        return value


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("date", help="the session the emails are for, YYYY-MM-DD")
    ap.add_argument("sent_at_et", help='when they were sent, "YYYY-MM-DD HH:MM:SS" US Eastern')
    ap.add_argument("--pilot-dir", type=Path, default=ROOT / "results/field_eval/pilot")
    args = ap.parse_args()
    session = datetime.strptime(args.date, DATE)
    sent = datetime.strptime(args.sent_at_et, TIME)
    if sent >= session.replace(hour=9, minute=30):
        raise SystemExit(f"{args.sent_at_et} is not before the {args.date} 09:30 open")
    date, sent_at = session.strftime(DATE), sent.strftime(TIME)

    path = args.pilot_dir / "email_sent_at.csv"
    rows = {}
    if path.exists():
        with open(path, newline="") as fh:
            for r in csv.DictReader(fh):
                rows[normalized(r["date"], DATE)] = normalized(r["sent_at_et"], TIME)
    replaced = rows.get(date)
    rows[date] = sent_at
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        w.writerows(sorted(rows.items()))
    note = f" (replaced {replaced})" if replaced and replaced != sent_at else ""
    print(f"{path}: {date} sent at {sent_at} ET{note}")


if __name__ == "__main__":
    main()
