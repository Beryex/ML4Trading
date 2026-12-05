"""Did the data's last session close early? Run by run_daily.sh after extend_data.py.

    python scripts/field_eval/session_check.py --data-dir data_live [--session YYYY-MM-DD]
        [--summary results/field_eval/logs/summary_<D>.txt]

A full NYSE session has 13 regular 30-minute bars (starts 09:30 .. 15:30). The check counts each
symbol's regular bars on the session (default: the data's last session) and takes the median over
the symbols that have any; a median below 13 is an early close and prints a WARNING. VOO's count
and the NYSE calendar's close (pandas_market_calendars) are printed beside it; a disagreement
between the bar count and the calendar (e.g. bars still missing, or a pull before the close)
prints a second WARNING, and fewer than 90 % as many symbols with bars on the session as on the
previous one (the latest earlier date with bars) a third.

The warning is for the operator; nothing is changed. The frozen model reads the session's length
through its session-length columns, and after a half session every prediction of the next
session shifts by about -18 bp (P1-3: 27 Nov 2026; -20 to -34 bp after the 2022-2025 half
sessions), which tilts the book toward shorts.

With --summary the lines are also appended to the run's summary file, with the dividends kept
by the evening's pull (<data-dir>/live_extension.json).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

TZ = "America/New_York"
FULL_SESSION_BARS = 13
BENCHMARK = "VOO"
#: Fewer symbols with bars on the session than this share of the previous session's: a WARNING.
MIN_SYMBOL_SHARE = 0.9


def regular_bars(ts: pd.Series) -> pd.Series:
    """The bar starts of ``ts`` inside the regular session (09:30 .. 15:30 ET)."""
    t = ts.dt.tz_convert(TZ) if ts.dt.tz is not None else ts
    hm = t.dt.hour * 60 + t.dt.minute
    return t[(hm >= 9 * 60 + 30) & (hm <= 15 * 60 + 30)]


def bar_counts(data_dir: Path, session: pd.Timestamp | None = None):
    """(session, per-symbol count of its regular bars, the data's last session, (the previous
    session, its number of symbols with bars)) over <data_dir>/bars_30min/*.parquet; the session
    defaults to the data's last (the latest bar date of any symbol), the previous session is the
    latest earlier date with a bar of any symbol (None, 0 if there is none). Symbols without a bar
    on the session are left out."""
    days = {}
    for p in sorted((data_dir / "bars_30min").glob("*.parquet")):
        t = regular_bars(pd.read_parquet(p, columns=["ts"])["ts"])
        if len(t):
            days[p.stem] = t.dt.tz_localize(None).dt.normalize()
    last = max(d.max() for d in days.values())
    session = last if session is None else pd.Timestamp(session).normalize()
    counts = pd.Series({s: int((d == session).sum()) for s, d in days.items()}, dtype=int)
    before = [d[d < session].max() for d in days.values() if (d < session).any()]
    prev = max(before) if before else None
    n_prev = sum(bool((d == prev).any()) for d in days.values()) if prev is not None else 0
    return session, counts[counts > 0], last, (prev, n_prev)


def nyse_close(session: pd.Timestamp) -> pd.Timestamp | None:
    """The NYSE calendar's close of ``session`` (ET), None if it is not a session."""
    import pandas_market_calendars as mcal

    day = session.strftime("%Y-%m-%d")
    sched = mcal.get_calendar("NYSE").schedule(start_date=day, end_date=day)
    return None if sched.empty else sched["market_close"].iloc[0].tz_convert(TZ)


def check(
    session: pd.Timestamp,
    counts: pd.Series,
    close: pd.Timestamp | None,
    previous: tuple[pd.Timestamp | None, int] = (None, 0),
) -> dict:
    """The facts and the flags of one session's bar counts (``bar_counts``), calendar close and
    the previous session's number of symbols with bars (``bar_counts``)."""
    median = float(counts.median()) if len(counts) else 0.0
    early = median < FULL_SESSION_BARS
    calendar_early = close is not None and (close.hour, close.minute) < (16, 0)
    prev, n_prev = previous
    return {
        "session": session,
        "median_bars": median,
        "symbols": len(counts),
        "voo_bars": int(counts.get(BENCHMARK, 0)),
        "nyse_close": None if close is None else close.strftime("%H:%M"),
        "early_close": early,
        "calendar_agrees": close is not None and early == calendar_early,
        "previous_session": prev,
        "previous_symbols": n_prev,
        "few_symbols": n_prev > 0 and len(counts) < MIN_SYMBOL_SHARE * n_prev,
    }


def report(facts: dict) -> list[str]:
    """The log lines of ``check``'s facts: the session's facts, then any WARNING."""
    s = facts["session"]
    close = facts["nyse_close"] or "no session"
    last = facts.get("last_session", s)
    lines = [f"data last session: {last:%Y-%m-%d (%a)}"]
    if s != last:
        lines.append(f"session checked: {s:%Y-%m-%d (%a)}")
    lines += [
        f"bars on it: median {facts['median_bars']:g} of {FULL_SESSION_BARS} over "
        f"{facts['symbols']} symbols ({BENCHMARK} {facts['voo_bars']}); NYSE close {close}",
        f"early close: {'YES' if facts['early_close'] else 'no'}",
    ]
    if facts["early_close"]:
        lines.append(
            f"WARNING: {s:%Y-%m-%d} closed early ({facts['median_bars']:g} of "
            f"{FULL_SESSION_BARS} bars): the next session's predictions read a half session "
            "and all shift by about -18 bp, tilting the book short (P1-3). The recommendations "
            "are built unchanged."
        )
    if not facts["calendar_agrees"]:
        lines.append(
            f"WARNING: the bar count ({facts['median_bars']:g}) and the NYSE calendar (close "
            f"{close}) disagree on {s:%Y-%m-%d}: check the extend log (bars missing, or a pull "
            "before the close?)."
        )
    if facts.get("few_symbols"):
        lines.append(
            f"WARNING: only {facts['symbols']} symbols have bars on {s:%Y-%m-%d} vs "
            f"{facts['previous_symbols']} on the previous session "
            f"({facts['previous_session']:%Y-%m-%d}): check the extend log."
        )
    return lines


def dividend_line(data_dir: Path) -> str:
    """The pull's dividend counts from <data_dir>/live_extension.json."""
    p = data_dir / "live_extension.json"
    info = json.loads(p.read_text()).get("dividends") if p.exists() else None
    if not info:
        return "dividends: no counts in live_extension.json"
    return (
        f"dividends: {info['appended']} appended (latest ex-date "
        f"{info['latest_appended_ex_date']}); dropped {info['in_dataset']} already in the "
        f"dataset, {info['ex_on_or_before_dataset_end'] + info['ex_after_pull_end']} out of "
        f"range; query {'widened' if info['query']['widened'] else 'NOT widened'}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data_live"))
    ap.add_argument("--session", default=None, help="default: the data's last session")
    ap.add_argument("--summary", type=Path, default=None, help="append the lines to this file")
    args = ap.parse_args()
    session, counts, last, previous = bar_counts(args.data_dir, args.session)
    facts = check(session, counts, nyse_close(session), previous)
    lines = report({**facts, "last_session": last})
    lines.append(dividend_line(args.data_dir))
    print("\n".join(lines), flush=True)
    if args.summary is not None:
        with open(args.summary, "a") as fh:
            fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
