"""P0-3 / R4: the field pilot so far: protocol, decision time, follow rate, and returns against
the follow-all account and VOO, by group for the slides and the report, by participant only in
the git-ignored pilot_private/. Rerun after every pilot day, and on a session's morning after its
09:25 reply deadline.

    python scripts/final/p0_3_pilot.py [--pilot-root <snapshot>/results/field_eval]
        [--as-of "2026-11-30 09:25"]

The pilot root defaults to $ML4T_PILOT_ROOT, else the pilot's own results/field_eval. Reads the
pilot snapshot and never writes to it: recs/<D>.csv, pilot/decisions/<D>.csv,
pilot/state/<D>.json (ledger.py's accounts after session D, ENGINE = follows every
recommendation, VOO = bought at the Day 1 open), pilot/deviations.csv, pilot/roster.csv,
pilot/NOTES.txt and, if they exist, pilot/email_sent_at.csv (date = the session, sent_at_et =
"YYYY-MM-DD HH:MM[:SS]" ET of that session's email, from a team member's inbox),
pilot/sent_times.csv (trade_date, sent_at_et: the operator's send times, to the minute; where
the two conflict the operator's is used, see send_times) and pilot/on_time_overrides.csv (date,
participant_id, reason: replies the team ruled on time; the group outputs count them as replied
by 09:25 and 09:30, pilot_private/ keeps the arrival time and flags the override). Every
session from Day 1 whose emails were built (pilot/sent/<D>/) or sent, or that has a decisions or
a state file, is covered. A session without a state file yet (no results) gets protocol and
timing, and planned follow rates: the decision targets valued at the previous close
(recs/<D>.csv's reference prices); its accounts are pending. Until its decisions file exists
every reply is pending.

Follow rates and returns come in two versions (T4's ``protocol`` column): ``as_applied``, the
ledger's accounts, which apply a late reply when the team chose to; and ``original_protocol``,
PILOT_PROTOCOL.md as fixed on 2026-11-18: a reply submitted after 09:30 is left out and the
participant keeps the previous session's positions. An account a left-out reply changes is
replayed from that session on with ledger.py's rules and the state files' prices.

What is read from the private files: from the roster participant_id -> group, and the first
names and email addresses only to count them in the outputs (the privacy scan; never printed or
written); from the decisions only ids, symbols, targets, decision words, confidence and the
leading timestamp; nothing of the reply rows the state files copy; from deviations.csv only
date, id and label; from on_time_overrides.csv only date and id; from NOTES.txt only the email
send times and the position-limit cuts. Names, email addresses and reply text never enter an
output.

Writes (all git-ignored). For the slides and the report: group means only (recommendation group,
control group, follow-all, VOO), as applied; no participant id, row or line:
  results/final/tables/R4_T4_group.csv         T4-group: per session and row
  results/final/figures/F4_pilot_accounts.png  and tables/F4_pilot_accounts.csv: group means
  results/final/sections/P0-3.md, R4.md        slide answer, T4-group, checks, assumptions
Per participant, both protocols, in results/final/pilot_private/ only:
  P0-3_T4_follow_and_timing.csv  per protocol, participant and session
  P0-3_group_summary.csv         by protocol and group: n, mean, median, min, max
  P0-3_positions.csv             per protocol, participant, session, stock
  P0-3_decisions.csv             per decision row (no reply text)
  P0-3_private.md                the per-participant section: T4, the original protocol, problems
  figures/F4_pilot_accounts_by_participant.png (+ tables/ its CSV)
Round 1's per-participant files in tables/ (LEGACY) are deleted on every run.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from common import ROOT, md_table, out_dir
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from plotstyle import PILOT_COLOR, TEXT_2, figure, label_line_ends, save, usd

sys.path.insert(0, str(ROOT / "scripts" / "field_eval"))
from build_mail import DAY1, day_no  # noqa: E402
from ledger import (  # noqa: E402
    BORROW_PER_SESSION,
    CAPITAL,
    HALF_SPREAD,
    MIN_ORDER,
    PER_SHARE,
    fresh,
)

DEFAULT_ROOT = Path(os.environ.get("ML4T_PILOT_ROOT", ROOT / "results" / "field_eval"))
#: The pilot's last session (Day 6): F4 says "pilot complete" once it has results.
LAST_DAY = "2026-12-04"
TZ = "America/New_York"
DEADLINE, OPEN = "09:25", "09:30"
FOLLOW_ALL, VOO = "Follow-all", "VOO"
GROUPS = ("recommendation", "control")
AS_APPLIED, ORIGINAL = "as_applied", "original_protocol"
DEC_COLS = ["participant_id", "symbol", "target_shares", "decision", "confidence"]
STAMP = r"\d{4}-\d{2}-\d{2}[ T]\d{1,2}:\d{2}"
#: "2026-11-25 21:4x ET: Day 1 (Fri 11/27) emails sent ..." -> 21:45 for the session 11/27;
#: "2026-11-30 ~17:40 ET: <other news>, Day 3 (Tue 12/1) emails sent ..." -> 17:40 for 12/1.
SEND_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2}) ~?(\d{1,2}):(\d)([x\d]) ET: .*?Day \d+ \(\w+ (\d{1,2})/(\d{1,2})\)"
    r" emails sent"
)
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
#: Where a session's send time comes from, best first (send_times).
EXACT, OPERATOR, NOTED = "email_sent_at.csv", "sent_times.csv", "NOTES.txt (approx.)"
#: email_sent_at.csv's time (an inbox's arrival, to the second) and the operator's (to the
#: minute) record the same send when their minutes are at most this far apart.
SEND_SLACK = pd.Timedelta(minutes=1)
#: "P9 capped 40->38 XYZ." (a made-up example): the operator cut an order to the position limit by
#: hand (a symbol may hold an inner period, BRK.B, never a trailing one).
CAP_RE = re.compile(r"\b(P\d+) capped (-?\d+) ?-> ?(-?\d+) ([A-Z]+(?:\.[A-Z]+)*)")
CENT = 0.0051  # one value rounded to the cent
TOL = 0.011  # a sum of two values rounded to the cent
KEYS = ["protocol", "date", "day", "participant_id", "group"]
FLAGS = [
    "replied", "replied_before_0925", "replied_before_0930", "parsed", "capped_or_adjusted",
    "used_no_change",
]  # fmt: skip
TIMING = ["decision_minutes", "minutes_left_before_open"]
FOLLOW = ["F", "D", "exact_follow", "partial_follow", "off_list_exposure"]
#: F, D and exact_follow of the book the decision rows ask for, at the previous close.
PLANNED = ["F_planned", "D_planned", "exact_planned"]
MONEY = ["account_value", "pnl_day", "pnl_total", "costs", "costs_total", "gap_vs_follow_all"]
T4_COLS = [*KEYS, *FLAGS, *TIMING, *FOLLOW, *PLANNED, *MONEY, "send_time_approx",
           "on_time_override", "returns_status", "deviations"]  # fmt: skip
#: T4's yes/no columns besides FLAGS (never pending).
MARKS = ["send_time_approx", "on_time_override"]
METRICS = FLAGS + TIMING + FOLLOW + MONEY  # what the group summary describes
#: Over all sessions these are the last session's value; pnl_day and costs have none.
LAST = ["account_value", "pnl_total", "costs_total", "gap_vs_follow_all"]
PER_SESSION = ["pnl_day", "costs"]
#: T4-group's rows: the two groups' means, then the benchmarks.
GROUP_ROW = {"recommendation": "Recommendation group (mean)", "control": "Control group (mean)"}
GROUP_COLS = [
    "date", "day", "row", "n", "replies_recorded", "replied_by_0925", "pending",
    "share_replied_by_0925", "F", "D", "follow_basis", "account_value", "pnl_total", "results",
]  # fmt: skip
#: Round 1's per-participant tables, out of tables/ for good (now in pilot_private/).
LEGACY = ["P0-3_T4_follow_and_timing.csv", "P0-3_group_summary.csv"]


# ---------------------------------------------------------------- reading the snapshot


def read_decisions(path: Path) -> pd.DataFrame:
    """One session's decision rows, without the reason column; the timestamp keeps only its
    leading date and time (some carry an operator's annotation, flagged and never copied). A
    time that does not parse (25:10, or no time) is left blank and reported."""
    keep = [*DEC_COLS, "submitted_at_et"]
    df = pd.read_csv(path, usecols=lambda c: c in keep, dtype=str, keep_default_na=False)
    df = df.reindex(columns=keep, fill_value="")
    stamp = df.pop("submitted_at_et").str.strip()
    lead = stamp.str.extract(f"^({STAMP})", expand=False)
    return df.assign(
        symbol=df["symbol"].str.strip().str.upper(),
        decision=df["decision"].str.strip().str.lower(),
        target=pd.to_numeric(df["target_shares"], errors="coerce"),
        submitted=pd.to_datetime(
            lead.str.replace("T", " ", regex=False), format="%Y-%m-%d %H:%M", errors="coerce"
        ),
        annotated=lead.notna() & (lead != stamp),
    ).drop(columns="target_shares")


def read_state(path: Path) -> dict:
    st = json.loads(path.read_text())
    for acct in st.values():
        if isinstance(acct, dict):
            acct.pop("decisions", None)  # the copied reply rows (reason text included)
    return st


def note_lines(pilot: Path) -> list[str]:
    """NOTES.txt's lines (none when it is absent)."""
    notes = pilot / "NOTES.txt"
    return notes.read_text().splitlines() if notes.exists() else []


def send_times(
    pilot: Path,
) -> tuple[dict[str, tuple[pd.Timestamp, str]], dict[str, pd.Timestamp]]:
    """({session: (its email's send time in ET, its source)}, {session: an email_sent_at.csv
    time not used}). email_sent_at.csv (to the second) wins unless the operator's
    sent_times.csv (to the minute) has the session at a minute more than SEND_SLACK away: the
    two then conflict and the operator's is used (both files' session dates stripped). A
    session in neither file falls back on NOTES.txt, whose "21:4x" is read as the middle of its
    range, 21:45 (approximate)."""
    out: dict[str, tuple[pd.Timestamp, str]] = {}
    for line in note_lines(pilot):
        if m := SEND_RE.match(line):
            y, mo, d, hh, tens, unit, smo, sd = m.groups()
            minute = int(tens) * 10 + (5 if unit == "x" else int(unit))
            year = int(y) + (int(smo) < int(mo))
            session = f"{year}-{int(smo):02d}-{int(sd):02d}"
            out[session] = (pd.Timestamp(f"{y}-{mo}-{d} {hh}:{minute:02d}"), NOTED)
    operator = pilot / OPERATOR
    if operator.exists():
        for r in pd.read_csv(operator, dtype=str).itertuples():
            out[r.trade_date.strip()] = (pd.Timestamp(r.sent_at_et), OPERATOR)
    rejected: dict[str, pd.Timestamp] = {}
    exact = pilot / EXACT
    if exact.exists():
        for r in pd.read_csv(exact, dtype=str).itertuples():
            session = r.date.strip()
            t, (op, src) = pd.Timestamp(r.sent_at_et), out.get(session, (pd.NaT, None))
            if src == OPERATOR and abs(t.floor("min") - op) > SEND_SLACK:
                rejected[session] = t
            else:
                out[session] = (t, EXACT)
    return out, rejected


def cap_notes(pilot: Path) -> list[tuple[str, str, int, int, str]]:
    """(note date, id, requested, held, symbol) of every order the operator cut by hand."""
    out = []
    for line in note_lines(pilot):
        date = line[:10]
        for m in CAP_RE.finditer(line):
            out.append((date, m[1], int(m[2]), int(m[3]), m[4]))
    return out


def built_at(pilot: Path, session: str) -> pd.Timestamp:
    """When the session's emails were written (sent/<D>/ file times; NaT if absent)."""
    files = list((pilot / "sent" / session).glob("P*.txt"))
    if not files:
        return pd.NaT
    t = max(f.stat().st_mtime for f in files)
    return pd.Timestamp(t, unit="s", tz="UTC").tz_convert(TZ).tz_localize(None).floor("s")


def session_close(day: str) -> pd.Timestamp:
    """The session's scheduled close in ET (13:00 on a half day)."""
    s = mcal.get_calendar("NYSE").schedule(start_date=day, end_date=day)
    if s.empty:
        raise SystemExit(f"{day} is not an NYSE session")
    return s["market_close"].iloc[0].tz_convert(TZ).tz_localize(None)


# ---------------------------------------------------------------- accounts


def prices_of(state: dict) -> tuple[dict[str, float], dict[str, float], set[str]]:
    """(official open, official close, symbols without a bar) of the session, as its state
    file records them: opens from every account's positions and fills, closes from the
    positions that had a bar (ledger.py gives one without a bar open NaN and its last close)."""
    opens: dict[str, float] = {}
    closes: dict[str, float] = {}
    no_bar: set[str] = set()
    for a in state.values():
        if isinstance(a, dict) and "positions" in a:
            for s, v in a["positions"].items():
                if v["open"] == v["open"]:
                    opens[s], closes[s] = v["open"], v["close"]
                else:
                    no_bar.add(s)
            opens |= {t["symbol"]: t["price"] for t in a["trades"]}
    return opens, closes, no_bar


def book(acct: dict) -> dict[str, int]:
    return {s: v["shares"] for s, v in acct["positions"].items()}


def book_at_open(prev: dict, acct: dict, px: dict) -> tuple[float, dict[str, float]]:
    """(account value at the open = previous cash + previous positions at today's open,
    {symbol: signed weight of the position after the open's trades, valued at the open})."""
    av = prev["cash"] + sum(
        v["shares"] * px.get(s, v["close"]) for s, v in prev["positions"].items()
    )
    return av, {s: v["shares"] * px.get(s, v["close"]) / av for s, v in acct["positions"].items()}


def follow(w: dict, rec: dict, held: dict, rec_held: dict) -> dict[str, float]:
    """FOLLOW of a book (weights ``w``, shares ``held``) against the recommended one (``rec``,
    ``rec_held``): size-weighted overlap F; the shares of recommended names held on the
    recommended side (D), with exactly the recommended shares (exact) or another number
    (partial, = D - exact); and the off-list exposure."""
    off = sum(abs(x) for s, x in w.items() if s not in rec)
    if not rec:
        return dict.fromkeys(FOLLOW[:-1], np.nan) | {"off_list_exposure": off}
    same = [s for s, r in rec.items() if np.sign(w.get(s, 0.0)) == np.sign(r)]
    exact = sum(held.get(s, 0) == rec_held[s] for s in rec)
    return {
        "F": sum(min(abs(w[s]), abs(rec[s])) for s in same) / sum(abs(r) for r in rec.values()),
        "D": len(same) / len(rec),
        "exact_follow": exact / len(rec),
        "partial_follow": (len(same) - exact) / len(rec),
        "off_list_exposure": off,
    }


def account_metrics(prev, acct, px, w_rec, rec_held, eng, costs_before) -> tuple[dict, dict]:
    """(T4's FOLLOW and MONEY of an account after a session, its weights at the open)."""
    _, w = book_at_open(prev, acct, px)
    return follow(w, w_rec, book(acct), rec_held) | {
        "account_value": acct["equity"],
        "pnl_day": acct["pnl_today"],
        "pnl_total": acct["pnl_total"],
        "costs": acct["costs_today"],
        "costs_total": costs_before + acct["costs_today"],
        "gap_vs_follow_all": round(acct["equity"] - eng["equity"], 2),
    }, w


def trade_cost(cur: float, q: float, price: float) -> float:
    """ledger.py's cost of an order of ``q`` shares on a position of ``cur`` at ``price``: the
    commission, plus half the spread on the shares that reduce the position."""
    exit_sh = min(abs(q), abs(cur)) if cur * q < 0 else 0
    return max(MIN_ORDER, PER_SHARE * abs(q)) + HALF_SPREAD * exit_sh * price


def targets_of(rows: pd.DataFrame, where: str) -> dict[str, int]:
    """{symbol: shares wanted after the open} as ledger.py reads a participant's decision rows:
    the rows with a stock, in file order, the last one per stock winning."""
    out: dict[str, int] = {}
    for s, t in rows.loc[rows["symbol"] != "", ["symbol", "target"]].itertuples(index=False):
        if not (t == t and t % 1 == 0):
            raise SystemExit(f"{where}: {s} has no whole-share target, yet the ledger applied it")
        out[s] = int(t)
    return out


def planned_follow(rec_file: Path, prev: dict, dec: pd.DataFrame, known: set) -> dict:
    """{id: F, D and exact_follow planned} of the book each participant's decision rows ask for
    (the previous positions, each stock with a whole-share target set to it), valued at the
    previous close: recs/<D>.csv's reference prices over the previous close's account value,
    against the recommended book there (recs' shares = the follow-all account's targets, over
    its previous account value). Only participants in ``known`` (replied, or the deadline has
    passed with the decisions recorded); none without the recs file."""
    if not rec_file.exists():
        return {}
    recs = pd.read_csv(rec_file)
    recs = recs[recs["shares"] != 0]
    ref = dict(zip(recs["symbol"], recs["ref_price_prev_close"], strict=True))
    rec_held = {s: int(n) for s, n in zip(recs["symbol"], recs["shares"], strict=True)}
    eng_eq = prev.get("ENGINE", fresh())["equity"]
    w_rec = {s: n * ref[s] / eng_eq for s, n in rec_held.items()}
    out = {}
    for p in sorted(known):
        mine = dec[(dec["participant_id"] == p) & (dec["symbol"] != "")]
        whole = mine[mine["target"].notna() & (mine["target"] % 1 == 0)]
        prev_p = prev.get(p, fresh())
        held = book(prev_p) | {s: int(t) for s, t in whole[["symbol", "target"]].values}
        w = {s: n * ref[s] / prev_p["equity"] for s, n in held.items() if s in ref}
        f = follow(w, w_rec, held, rec_held)
        out[p] = {"F_planned": f["F"], "D_planned": f["D"], "exact_planned": f["exact_follow"]}
    return out


def replay_session(prev: dict, targets: dict[str, int], prices: tuple) -> tuple[dict, list]:
    """One account's session under ledger.py's rules: from ``prev`` (its state after the
    previous session), every target fills at the open, borrow is charged on the shorts' close
    value, and the account is valued at the close; a stock without a bar keeps its position at
    its last close. This mirrors ledger.main's per-account loop, which has no function to
    import; the replay check holds it to the ledger's own accounts to the cent. Returns (the
    account, []), or ({}, the stocks whose open or close the state file lacks)."""
    opens, closes, no_bar = prices
    cash, pos = prev["cash"], book(prev)
    trades, costs, missing = [], 0.0, []
    for s, tgt in targets.items():
        cur = pos.get(s, 0)
        q = tgt - cur
        if q == 0 or s in no_bar:
            continue
        if s not in opens:
            missing.append(s)
            continue
        c = trade_cost(cur, q, opens[s])
        cash -= q * opens[s] + c
        costs += c
        pos[s] = tgt
        trades.append({"symbol": s, "shares": q, "price": opens[s], "cost": round(c, 2)})
    missing += [s for s, n in pos.items() if n and s not in closes and s not in no_bar]
    if missing:
        return {}, sorted(set(missing))
    borrow = sum(-n * closes[s] for s, n in pos.items() if n < 0 and s in closes)
    borrow *= BORROW_PER_SESSION
    cash -= borrow
    costs += borrow
    positions = {}
    for s, n in sorted(pos.items()):
        if n:
            o, c = (opens[s], closes[s]) if s in closes else (np.nan, prev["positions"][s]["close"])
            positions[s] = {"shares": n, "open": o, "close": c, "value": round(n * c, 2)}
    eq = cash + sum(v["value"] for v in positions.values())
    gross = sum(abs(v["value"]) for v in positions.values())
    return {
        "cash": round(cash, 2),
        "positions": positions,
        "equity": round(eq, 2),
        "pnl_today": round(eq - prev["equity"], 2),
        "pnl_total": round(eq - CAPITAL, 2),
        "gross": round(gross, 2),
        "room": round(max(eq - gross, 0.0), 2),
        "trades": trades,
        "costs_today": round(costs, 2),
    }, []


def same_account(x: dict, y: dict) -> bool:
    """The same positions, and the same cash, equity, P&L, gross and costs to the cent."""
    keys = ("cash", "equity", "pnl_today", "pnl_total", "gross", "costs_today")
    return book(x) == book(y) and all(abs(x[k] - y[k]) < 0.005 for k in keys)


def ledger_issues(day: str, name: str, prev: dict, a: dict) -> list[str]:
    """Every way the account's arithmetic fails to reconcile with ledger.py's rules."""
    bad: list[str] = []

    def chk(what: str, got: float, want: float, tol: float) -> None:
        if not abs(got - want) <= tol:
            bad.append(f"{day} {name}: {what} {got:,.2f}, recomputed {want:,.2f}")

    pos = a["positions"]
    for s, v in pos.items():
        chk(f"{s} value", v["value"], v["shares"] * v["close"], CENT)
    chk(
        "equity vs cash + sum(shares x close)",
        a["equity"],
        a["cash"] + sum(v["value"] for v in pos.values()),
        TOL,
    )
    chk("pnl_today vs equity change", a["pnl_today"], a["equity"] - prev["equity"], TOL)
    chk("pnl_total vs equity - capital", a["pnl_total"], a["equity"] - CAPITAL, TOL)
    chk("gross", a["gross"], sum(abs(v["value"]) for v in pos.values()), TOL)
    held, cash, fees = book(prev), prev["cash"], 0.0
    for t in a["trades"]:
        cur, q = held.get(t["symbol"], 0), t["shares"]
        chk(f"{t['symbol']} trade cost", t["cost"], trade_cost(cur, q, t["price"]), CENT)
        held[t["symbol"]] = cur + q
        cash -= q * t["price"] + t["cost"]
        fees += t["cost"]
    if {s: n for s, n in held.items() if n} != book(a):
        bad.append(f"{day} {name}: positions differ from the previous positions plus the trades")
    borrow = BORROW_PER_SESSION * sum(
        -v["shares"] * v["close"] for v in pos.values() if v["shares"] < 0
    )
    slack = TOL + CENT * len(a["trades"])
    chk("cash vs previous cash - fills - costs", a["cash"], cash - borrow, slack)
    chk("costs_today vs trade costs + borrow", a["costs_today"], fees + borrow, slack)
    return bad


def voo_issues(day: str, voo: dict, prev: dict) -> list[str]:
    """Every way VOO's account (``voo``) fails ledger.py's rules: its day and total P&L, and
    its shares bought once at the Day 1 open (``prev``: the previous session's state)."""
    pv = prev.get("VOO", {"equity": CAPITAL, "shares": voo["shares"]})
    bad = []
    for what, got, want in [
        ("pnl_today", voo["pnl_today"], voo["equity"] - pv["equity"]),
        ("pnl_total", voo["pnl_total"], voo["equity"] - CAPITAL),
        ("shares", voo["shares"], pv["shares"]),
    ]:
        if not abs(got - want) <= TOL:
            bad.append(f"{day} VOO: {what} {got:,.2f}, recomputed {want:,.2f}")
    return bad


# ---------------------------------------------------------------- the analysis


def minutes(dt: pd.Timedelta) -> float:
    return dt / pd.Timedelta(minutes=1) if pd.notna(dt) else np.nan


def hhmm(t: pd.Timestamp) -> str:
    return f"{t:%H:%M}" if pd.notna(t) else "unknown"


def replied_by(cut: pd.Timestamp, has: bool, reply: pd.Timestamp, due: bool):
    """Replied at or before ``cut``: unknown for a reply without a readable time, and pending
    for no reply while the deadline has not passed yet."""
    if has:
        return bool(reply <= cut) if pd.notna(reply) else pd.NA
    return False if due else pd.NA


def tri(value: bool, known: bool):
    """A protocol flag, or pending (<NA>) while it cannot be known yet."""
    return bool(value) if known else pd.NA


def position_rows(d, p, proto, held, w, w_rec, rec_held, px) -> list[dict]:
    return [
        {
            "protocol": proto,
            "date": d,
            "participant_id": p,
            "symbol": s,
            "shares_after_open": held.get(s, 0),
            "rec_shares": rec_held.get(s, 0),
            "open": px.get(s, np.nan),
            "weight": w.get(s, 0.0),
            "rec_weight": w_rec.get(s, 0.0),
            "recommended": s in w_rec,
            "same_side": s in w_rec and np.sign(w.get(s, 0.0)) == np.sign(w_rec[s]),
            "exact": s in w_rec and held.get(s, 0) == rec_held[s],
        }
        for s in sorted(set(w) | set(w_rec))
    ]


def analyse(root: Path, as_of: pd.Timestamp) -> dict:
    pilot = root / "pilot"
    roster = pd.read_csv(pilot / "roster.csv", usecols=["participant_id", "group"], dtype=str)
    groups = dict(zip(roster["participant_id"], roster["group"], strict=True))
    ids = sorted(groups, key=lambda p: int(p[1:]))
    decisions = {f.stem: read_decisions(f) for f in sorted((pilot / "decisions").glob("*.csv"))}
    states = {f.stem: read_state(f) for f in sorted((pilot / "state").glob("*.json"))}
    dev_file = pilot / "deviations.csv"
    devs = (
        pd.read_csv(dev_file, usecols=["date", "participant_id", "deviation"], dtype=str)
        if dev_file.exists()
        else pd.DataFrame(columns=["date", "participant_id", "deviation"])
    )
    ov_file = pilot / "on_time_overrides.csv"
    ov = (
        pd.read_csv(ov_file, usecols=["date", "participant_id"], dtype=str)
        if ov_file.exists()
        else pd.DataFrame(columns=["date", "participant_id"])
    )
    overrides = set(zip(ov["date"].str.strip(), ov["participant_id"].str.strip(), strict=True))
    ruled = []  # the overrides applied: day, group, when the reply came
    (sent, rejected), caps = send_times(pilot), cap_notes(pilot)
    built = {f.name for f in pilot.glob("sent/*") if f.is_dir() and DATE_RE.fullmatch(f.name)}
    days = sorted(d for d in set(decisions) | set(states) | set(sent) | built if d >= DAY1)
    if not days:
        raise SystemExit(f"{root}: no decisions or state file from Day 1 ({DAY1}) on")
    empty = pd.DataFrame(  # a session without a decisions file, typed as read_decisions'
        {c: pd.Series(dtype=object) for c in [*DEC_COLS[:2], "decision", "confidence"]}
        | {
            "target": pd.Series(dtype=float),
            "submitted": pd.Series(dtype="datetime64[ns]"),
            "annotated": pd.Series(dtype=bool),
        }
    )

    rows: dict[str, list[dict]] = {AS_APPLIED: [], ORIGINAL: []}
    bench, positions, dec_rows, sessions, late_applied = [], [], [], [], []
    problems, checks, ledger_bad = [], [], []
    costs_total: dict[tuple[str, str], float] = {}
    exact_through: dict[str, bool] = {}
    replayed: dict[str, dict | None] = {}  # original protocol: the account after the last session
    diverged: set[str] = set()  # accounts a left-out reply has changed
    replay_checked = replay_failed = 0
    for d in days:
        n = day_no(d)
        deadline, open_t = pd.Timestamp(f"{d} {DEADLINE}"), pd.Timestamp(f"{d} {OPEN}")
        close_t = session_close(d)
        st = states.get(d)
        # A missing reply is "no reply" once the deadline has passed and the replies have been
        # copied into the decisions file (or the ledger has run); until then it is pending.
        recorded = d in decisions or st is not None
        due = as_of >= deadline and recorded
        if not recorded:
            problems.append(
                f"Day {n}: no decisions recorded yet (pilot/decisions/{d}.csv absent as of "
                f"{as_of:%Y-%m-%d %H:%M} ET); every reply is pending"
            )
        prev_day = max((x for x in states if x < d), default=None)
        prev = states[prev_day] if prev_day else {}
        dec = decisions.get(d, empty)
        stray = sorted(set(dec["participant_id"]) - set(ids))
        if stray:
            problems.append(f"Day {n}: decision rows for ids not in the roster: {stray}")
        sent_at, source = sent.get(d, (pd.NaT, "none"))
        approx = source == NOTED
        if st:
            lacking = [k for k in ("ENGINE", "VOO") if k not in st]
            if lacking:
                raise SystemExit(f"state/{d}.json has no {' or '.join(lacking)} account")
            prices = prices_of(st)
            px = prices[0]
            eng, prev_eng = st["ENGINE"], prev.get("ENGINE", fresh())
            rec_held = book(eng)
            _, w_rec = book_at_open(prev_eng, eng, px)
            rec_file = root / "recs" / f"{d}.csv"
            if rec_file.exists():
                listed = pd.read_csv(rec_file)
                listed = set(listed.loc[listed["shares"] != 0, "symbol"])
                if listed != set(w_rec):
                    problems.append(
                        f"Day {n}: follow-all holds {sorted(w_rec)}, recs lists {sorted(listed)}"
                    )
            costs_total["ENGINE"] = costs_total.get("ENGINE", 0.0) + eng["costs_today"]
            gross_open = sum(abs(x) for x in w_rec.values())
            bench += [
                {
                    "date": d,
                    "day": n,
                    "account": FOLLOW_ALL,
                    "account_value": eng["equity"],
                    "pnl_day": eng["pnl_today"],
                    "pnl_total": eng["pnl_total"],
                    "costs": eng["costs_today"],
                    "costs_total": costs_total["ENGINE"],
                    "gross_at_open": gross_open,
                },
                {
                    "date": d,
                    "day": n,
                    "account": VOO,
                    "account_value": st["VOO"]["equity"],
                    "pnl_day": st["VOO"]["pnl_today"],
                    "pnl_total": st["VOO"]["pnl_total"],
                    "costs": 0.0,
                    "costs_total": 0.0,
                    "gross_at_open": np.nan,
                },
            ]
            if gross_open > 1 + 1e-9:
                problems.append(
                    f"Day {n}: the follow-all book is {gross_open:.1%} of its account value at "
                    "the open, over the 100% position limit participants are cut to"
                )
            ledger_bad += ledger_issues(d, "ENGINE", prev_eng, eng)
            ledger_bad += voo_issues(d, st["VOO"], prev)
        replies = dec.dropna(subset=["submitted"])
        # a reply's minute-resolution time is "before the send" only in an earlier minute
        early_ids = replies.loc[replies["submitted"] < sent_at.floor("min"), "participant_id"]
        early = ", ".join(sorted(set(early_ids)))
        written = built_at(pilot, d)
        sessions.append(
            {
                "date": d,
                "day": n,
                "results": "in" if st else "pending",
                "send_time_used": sent_at,
                "send_time_source": source,
                "send_time_not_used": rejected.get(d, pd.NaT),
                "emails_written (file time)": written,
                "earliest_reply": replies["submitted"].min(),
                "replies_recorded": dec.loc[
                    dec["participant_id"].isin(ids), "participant_id"
                ].nunique(),
                "replies_before_send": early,
                "n_replies_before_send": len(set(early_ids)),
            }
        )
        if pd.isna(sent_at):
            problems.append(f"Day {n}: no email send time recorded; decision minutes left blank")
        elif approx:
            problems.append(
                f"Day {n}: no email send time in pilot/{EXACT} or pilot/{OPERATOR}; "
                f"NOTES.txt's approximate time read as {sent_at:%Y-%m-%d %H:%M} ET"
            )
        if d in rejected:
            x = rejected[d]
            k = replies.loc[replies["submitted"] < x.floor("min"), "participant_id"].nunique()
            problems.append(
                f"Day {n}: pilot/{EXACT}'s {x:%Y-%m-%d %H:%M:%S} conflicts with the operator's "
                f"pilot/{OPERATOR} ({sent_at:%Y-%m-%d %H:%M})"
                + (f"; {k} repl{'y' if k == 1 else 'ies'} came before it" if k else "")
                + f"; the operator's {sent_at:%H:%M} is used"
            )
        if early:
            problems.append(
                f"Day {n}: {early} replied before the send time used ({hhmm(sent_at)}; earliest "
                f"reply {hhmm(replies['submitted'].min())}, emails written {hhmm(written)} by "
                "file time), so their decision minutes are negative and the send time is suspect"
            )

        waiting = []
        known_ids = {p for p in ids if due or (dec["participant_id"] == p).any()}
        planned = planned_follow(root / "recs" / f"{d}.csv", prev, dec, known_ids)
        for p in ids:
            mine = dec[dec["participant_id"] == p]
            has = len(mine) > 0
            reply = mine["submitted"].max()
            late = mine["submitted"] > open_t  # left out under the original protocol
            my_devs = devs.loc[(devs["date"] == d) & (devs["participant_id"] == p), "deviation"]
            no_change = mine["decision"].eq("no change") | mine["symbol"].eq("")
            whole = mine["target"].notna() & (mine["target"] % 1 == 0)
            valid = (mine["symbol"].ne("") & whole) | no_change
            parse_dev = my_devs.str.contains("pars|form|unread", case=False).any()
            known = has or due
            if not known:
                waiting.append(p)
            unreadable = int(mine["submitted"].isna().sum())
            if unreadable:
                problems.append(
                    f"Day {n} {p}: {unreadable} of {len(mine)} decision rows have no readable "
                    "reply time"
                    + ("" if unreadable == len(mine) else "; the reply time is the readable rows'")
                )
            if mine["annotated"].any():
                problems.append(
                    f"Day {n} {p}: the reply time carries free text after the timestamp "
                    "(only the leading date and time is used)"
                )
            last = mine[mine["symbol"] != ""].drop_duplicates("symbol", keep="last")
            noted = [c for c in caps if c[1] == p and cap_day(c, states, decisions) == d]

            row = {
                "date": d,
                "day": n,
                "participant_id": p,
                "group": groups[p],
                "replied": tri(has, known),
                "replied_before_0925": replied_by(deadline, has, reply, due),
                "replied_before_0930": replied_by(open_t, has, reply, due),
                "parsed": tri(has and valid.all() and not parse_dev, known),
                "used_no_change": tri(no_change.any(), known),
                "decision_minutes": minutes(reply - sent_at),
                "minutes_left_before_open": minutes(open_t - reply),
                "send_time_approx": bool(approx) if pd.notna(sent_at) else pd.NA,
                "on_time_override": False,
                "deviations": "; ".join(my_devs),
                "capped_or_adjusted": True if noted else pd.NA,
            }
            if (d, p) in overrides:
                overrides.discard((d, p))
                if not has or pd.isna(reply):
                    problems.append(
                        f"Day {n} {p}: on_time_overrides.csv lists a session without a readable "
                        "reply time; not applied"
                    )
                elif reply > deadline:
                    row["on_time_override"] = True
                    when = "after the 09:30 open" if reply > open_t else "after 09:25"
                    ruled.append({"day": n, "group": groups[p], "when": when})
                    problems.append(
                        f"Day {n} {p}: counted on time (by 09:25 and 09:30) in the group outputs "
                        "by on_time_overrides.csv; its arrival time is kept here"
                    )
            if has and pd.notna(reply) and reply > open_t:
                held_late = book(st[p]) if st and p in st else None
                if not len(last):
                    what = "no change requested"
                elif held_late is not None and all(
                    held_late.get(s, 0) == t for s, t in last[["symbol", "target"]].values
                ):
                    what = "applied at the open anyway: its targets are held after the open"
                    late_applied.append(
                        {
                            "day": n,
                            "participant_id": p,
                            "hours": minutes(reply - open_t) / 60,
                            "after_close": reply > close_t,
                            "close": close_t,
                        }
                    )
                else:
                    what = "not applied (yet)"
                label = f"; deviations.csv: {'; '.join(my_devs)}" if len(my_devs) else ""
                when = f", after the {close_t:%H:%M} close" if reply > close_t else ""
                problems.append(
                    f"Day {n} {p}: reply {minutes(reply - open_t) / 60:.1f} h after the 09:30 "
                    f"open{when} ({what}{label})"
                )
            out = {
                AS_APPLIED: {"returns_status": "pending"},
                ORIGINAL: {"returns_status": "pending"},
            }
            if st and p not in st:
                problems.append(f"Day {n} {p}: missing from the state file")
                out = {k: {"returns_status": "missing"} for k in out}
                replayed[p] = None
            elif st:
                a, prev_p = st[p], prev.get(p, fresh())
                held = book(a)
                adjusted = [s for s, t in last[["symbol", "target"]].values if held.get(s, 0) != t]
                row["capped_or_adjusted"] = bool(adjusted or noted)
                if noted and not adjusted:
                    problems.append(
                        f"Day {n} {p}: an order was cut to the position limit by hand (NOTES.txt); "
                        "the decisions file holds the cut target, so the target-vs-held "
                        "comparison cannot see it (ledger.py applies no limit itself)"
                    )
                cols, w = account_metrics(
                    prev_p, a, px, w_rec, rec_held, eng, costs_total.get((AS_APPLIED, p), 0.0)
                )
                costs_total[(AS_APPLIED, p)] = cols["costs_total"]
                out[AS_APPLIED] = cols | {"returns_status": "done"}
                missing = sorted(s for s in set(book(prev_p)) | set(w) if s not in px)
                if missing:
                    problems.append(f"Day {n} {p}: no open price for {missing}; prior close used")
                gross = sum(abs(x) for x in w.values())
                if gross > 1 + 1e-9:
                    problems.append(
                        f"Day {n} {p}: positions are {gross:.1%} of the account value at the open, "
                        "over the 100% position limit"
                    )
                ledger_bad += ledger_issues(d, p, prev_p, a)
                exact_through[p] = exact_through.get(p, True) and held == rec_held
                if exact_through[p]:
                    diff = (a["equity"] - eng["equity"], a["cash"] - eng["cash"])
                    if max(abs(x) for x in diff) < 0.005:
                        checks.append(
                            f"{p} holds the follow-all book through Day {n} and matches "
                            "its cash and account value to the cent"
                        )
                    else:
                        problems.append(
                            f"Day {n} {p}: holds the follow-all book but differs "
                            f"from it by ${diff[0]:,.2f} equity, ${diff[1]:,.2f} cash"
                        )
                positions += position_rows(d, p, AS_APPLIED, held, w, w_rec, rec_held, px)

                # the original protocol: replay the account without the rows after 09:30
                where = f"Day {n} {p}"
                want = targets_of(mine[~late], where)
                o_prev = replayed.get(p, fresh())
                o, lacking = replay_session(o_prev, want, prices) if o_prev else ({}, [])
                if lacking:
                    problems.append(
                        f"{where}: the original-protocol replay needs prices the state file lacks "
                        f"({', '.join(lacking)}); its original-protocol returns are left blank "
                        "from this session on"
                    )
                replayed[p] = o or None
                if not o:
                    out[ORIGINAL] = {"returns_status": "not replayed"}
                else:
                    if p not in diverged and want == targets_of(mine, where):
                        replay_checked += 1
                        if not same_account(o, a):
                            replay_failed += 1
                            problems.append(
                                f"{where}: the original-protocol replay differs from the ledger's "
                                "account, though leaving out the late rows changes no target"
                            )
                    else:
                        diverged.add(p)
                    cols, w_o = account_metrics(
                        o_prev, o, px, w_rec, rec_held, eng, costs_total.get((ORIGINAL, p), 0.0)
                    )
                    costs_total[(ORIGINAL, p)] = cols["costs_total"]
                    out[ORIGINAL] = cols | {"returns_status": "done"}
                    if p in diverged and (g := sum(abs(x) for x in w_o.values())) > 1 + 1e-9:
                        problems.append(
                            f"{where}: the original-protocol replay holds {g:.1%} of the account "
                            "value at the open, over the position limit (no cut is modelled)"
                        )
                    positions += position_rows(d, p, ORIGINAL, book(o), w_o, w_rec, rec_held, px)
            out[AS_APPLIED] |= planned.get(p, {})
            for proto, cols in out.items():
                rows[proto].append({"protocol": proto, **row, **cols})
            for r, is_late in zip(mine.itertuples(), late, strict=True):
                dec_rows.append(
                    {
                        "date": d,
                        "participant_id": p,
                        "symbol": r.symbol,
                        "decision": r.decision,
                        "target_shares": r.target,
                        "confidence": r.confidence,
                        "submitted_at_et": r.submitted,
                        "timestamp_annotated": r.annotated,
                        "left_out_under_original_protocol": bool(is_late),
                        "held_after_open": book(st[p]).get(r.symbol, 0)
                        if st and p in st and r.symbol
                        else pd.NA,
                        "cap_note_requested": next(
                            (c[2] for c in noted if c[4] == r.symbol), pd.NA
                        ),
                    }
                )
        if waiting and recorded:
            problems.append(
                f"Day {n}: no reply yet (deadline not passed as of {as_of:%Y-%m-%d %H:%M} ET) "
                f"from {', '.join(waiting)}"
            )

    for d, p in sorted(overrides):  # what no session and participant above matched
        problems.append(f"on_time_overrides.csv lists {p} on {d}: no such reply; not applied")
    t4 = pd.DataFrame(rows[AS_APPLIED] + rows[ORIGINAL]).reindex(columns=T4_COLS)
    t4 = t4.round(dict.fromkeys(FOLLOW + PLANNED, 4))
    for c in FLAGS + MARKS:
        t4[c] = t4[c].astype("boolean")
    day_of = dict(zip(t4["date"], t4["day"], strict=False))
    for r in devs[~devs["participant_id"].isin(ids)].itertuples():
        when = f"Day {day_of[r.date]}" if r.date in day_of else r.date
        problems.append(f"{when} ({r.participant_id}): deviations.csv records '{r.deviation}'")
    if replay_checked and not replay_failed:
        checks.append(
            "The original-protocol replay (ledger.py's rules on the state files' prices) "
            f"reproduces the ledger's account to the cent in all {replay_checked} "
            "participant-sessions where leaving out the rows after 09:30 changes no target"
        )
    return {
        "t4": t4,
        "bench": pd.DataFrame(bench),
        "positions": pd.DataFrame(positions).round({"weight": 5, "rec_weight": 5}),
        "decisions": pd.DataFrame(dec_rows).astype({"target_shares": "Int64"}),
        "sessions": pd.DataFrame(sessions),
        "late_applied": late_applied,
        "problems": problems + ledger_bad,
        "ledger_bad": ledger_bad,
        "checks": checks + ([] if ledger_bad else [RECONCILED]),
        "exact": [p for p, ok in exact_through.items() if ok],
        "groups": groups,
        "ruled": ruled,
    }


def cap_day(cap: tuple, states: dict, decisions: dict) -> str | None:
    """The session a noted cut belongs to: the latest one up to the note's date in which the
    participant targeted the held count of that stock (else the latest session up to it)."""
    note_date, p, _, held, sym = cap
    cands = [d for d in sorted(set(states) | set(decisions)) if DAY1 <= d <= note_date]
    for d in reversed(cands):
        dec = decisions.get(d)
        if (
            dec is not None
            and (
                (dec["participant_id"] == p) & (dec["symbol"] == sym) & (dec["target"] == held)
            ).any()
        ):
            return d
    return cands[-1] if cands else None


# ---------------------------------------------------------------- summaries and outputs


def group_summary(t4: pd.DataFrame, bench: pd.DataFrame) -> pd.DataFrame:
    """n, mean, median, min, max of every T4 metric by protocol, group and session, and over
    all sessions (each participant's mean over the sessions; the last session's account value,
    total P&L, total costs and gap; no pnl_day or costs). Flags are 0/1, so their mean is the
    share. The benchmarks, the same under both protocols, come along with n = 1 and the same
    'all sessions' rule (their gross at the open: the mean)."""
    stats, mean_cols = [], [c for c in METRICS if c not in LAST + PER_SESSION]
    for proto, t in t4.groupby("protocol", sort=False):
        per = t[["date", "day", "participant_id", "group"]].join(t[METRICS].astype("Float64"))
        done = per[t["returns_status"] == "done"]
        overall = per.groupby(["participant_id", "group"])[mean_cols].mean()
        if len(done):
            overall = overall.join(done.groupby("participant_id")[LAST].last())
        per = pd.concat([per, overall.reset_index().assign(date="all", day=pd.NA)])
        long = per.melt(["date", "day", "participant_id", "group"], var_name="metric").dropna(
            subset=["value"]
        )
        stats.append(
            long.astype({"value": float})
            .groupby(["date", "group", "metric"], sort=False)["value"]
            .agg(n="count", mean="mean", median="median", min="min", max="max")
            .reset_index()
            .assign(protocol=proto)
        )
        if len(bench):
            b = bench.drop(columns="day")
            g = b.groupby("account", sort=False)
            whole = g[["account_value", "pnl_total", "costs_total"]].last()
            whole = whole.join(g[["gross_at_open"]].mean()).reset_index().assign(date="all")
            b = pd.concat([b, whole]).melt(["date", "account"], var_name="metric")
            b = b.dropna(subset=["value"]).rename(columns={"account": "group"})
            b = b.assign(n=1, mean=b["value"], median=b["value"], min=b["value"], max=b["value"])
            stats.append(b.drop(columns="value").assign(protocol=proto))
    out = pd.concat(stats, ignore_index=True)
    return out[["protocol", *out.columns.drop("protocol")]]


def money(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{'-' if x < 0 else '+'}${abs(x):,.2f}"


def pct(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{x:.0%}"


def day_label(date: str) -> str:
    return pd.Timestamp(date).strftime("%a %-d %b")


def span(days: list[tuple[int, str]]) -> str:
    if not days:
        return "no session"
    (n0, d0), (n1, d1) = days[0], days[-1]
    if n0 == n1:
        return f"Day {n0} ({day_label(d0)} {d0[:4]})"
    return f"Days {n0}-{n1} ({day_label(d0)} - {day_label(d1)} {d1[:4]})"


def late_note(late: dict, long: bool = False) -> str:
    """ "P9's Day 2 reply came after the 16:00 close" (a made-up example; long: "came 7.5 h
    after the 09:30 open, after the 16:00 close")."""
    close = f"after the {late['close']:%H:%M} close" if late["after_close"] else ""
    when = close or "after the 09:30 open"
    if long:
        when = ", ".join(filter(None, [f"{late['hours']:.1f} h after the 09:30 open", close]))
    return f"{late['participant_id']}'s Day {late['day']} reply came {when}"


def results_of(t4: pd.DataFrame, proto: str, last_date: str) -> dict:
    """A protocol's figures for the slide: each participant's mean follow rates by group, and
    the accounts at the last close with results."""
    r = t4[(t4["protocol"] == proto) & (t4["returns_status"] == "done")]
    by = {g: r[r["group"] == g].groupby("participant_id")[FOLLOW].mean() for g in GROUPS}
    end = r[r["date"] == last_date]
    rec_end = end[end["group"] == "recommendation"]
    return {
        "rec": by["recommendation"],
        "ctl": by["control"],
        "end": end,
        "mean": end.groupby("group")["pnl_total"].mean(),
        "gap": rec_end["gap_vs_follow_all"].mean(),
    }


def rec_follow(x: dict) -> str:
    rec = x["rec"]
    return (
        f"the recommendation group (n = {len(rec)}) held a mean {pct(rec['F'].mean())} of the "
        f"recommended portfolio by size (range {pct(rec['F'].min())}-{pct(rec['F'].max())}), "
        f"{pct(rec['D'].mean())} of the recommended names on the recommended side and "
        f"{pct(rec['exact_follow'].mean())} exactly as recommended (side and shares; "
        f"{pct(rec['partial_follow'].mean())} on the side at another size)"
    )


def slide_answer(t4: pd.DataFrame, bench: pd.DataFrame, done: list, late: list[dict]) -> str:
    applied = t4[t4["protocol"] == AS_APPLIED]
    timing = applied.dropna(subset=["minutes_left_before_open"])
    known = applied.dropna(subset=["replied_before_0925"])
    on_time = (
        f"{int(known['replied_before_0925'].sum())} of {len(known)} decisions so far came in "
        "by 09:25"
    )
    if len(timing):
        hours = timing["minutes_left_before_open"].median() / 60
        on_time += f", a median {hours:.1f} h before the open"
    if not done:
        return f"No session has results yet; {on_time}."
    last_n, last_date = done[-1]
    a = results_of(t4, AS_APPLIED, last_date)
    b = bench[bench["date"] == last_date].set_index("account")["pnl_total"]
    head = "Over" if len(done) > 1 else "On"
    s1 = (
        f"{head} {span(done)}, as applied, {rec_follow(a)}; the control group "
        f"(n = {len(a['ctl'])}) {pct(a['ctl']['F'].mean())} by size; {on_time}."
    )
    s2 = (
        f"At the Day {last_n} close total P&L ranged from {money(a['end']['pnl_total'].min())} "
        f"to {money(a['end']['pnl_total'].max())} across the {len(a['end'])} accounts (group "
        f"means: recommendation {money(a['mean'].get('recommendation', np.nan))}, control "
        f"{money(a['mean'].get('control', np.nan))}), against {money(b[FOLLOW_ALL])} for "
        f"following every recommendation and {money(b[VOO])} for VOO; the recommendation "
        f"group's mean gap to follow-all was {money(a['gap'])}."
    )
    if original_differences(t4).empty:
        same = (
            "Under the original protocol (replies after 09:30 left out) every figure is the same."
        )
        return f"{s1} {s2} {same}"
    o = results_of(t4, ORIGINAL, last_date)
    notes = "; ".join(late_note(x, long=True) for x in late)
    replies = "a late reply" if len(late) == 1 else "late replies"
    why = f"As applied includes {replies} the team applied at the open ({notes}). " if late else ""
    s3 = (
        f"{why}Under the original protocol (replies after 09:30 left out, the previous positions "
        f"kept) {rec_follow(o)}, the control group {pct(o['ctl']['F'].mean())} by size; total P&L "
        f"group means were recommendation {money(o['mean'].get('recommendation', np.nan))} and "
        f"control {money(o['mean'].get('control', np.nan))}, and the recommendation group's mean "
        f"gap to follow-all {money(o['gap'])}."
    )
    return f"{s1} {s2} {s3}"


def fmt_t4(t4: pd.DataFrame) -> pd.DataFrame:
    out = t4.drop(columns=["protocol", "date"]).astype(object)
    for c in FLAGS + MARKS:
        na = "pending" if c in FLAGS else ""
        out[c] = t4[c].map(lambda v, na=na: na if v is pd.NA else "yes" if v else "no")
    blank = t4["returns_status"].where(t4["returns_status"] != "done", "")
    for c in FOLLOW:
        out[c] = [f"{v:.0%}" if pd.notna(v) else s for v, s in zip(t4[c], blank, strict=True)]
    for c in PLANNED:
        out[c] = t4[c].map(lambda v: f"{v:.0%}" if pd.notna(v) else "")
    for c in TIMING:
        out[c] = t4[c].map(lambda v: f"{v:.0f}" if pd.notna(v) else "")
    for c in MONEY:
        out[c] = [f"{v:,.2f}" if pd.notna(v) else s for v, s in zip(t4[c], blank, strict=True)]
    return out


def original_differences(t4: pd.DataFrame) -> pd.DataFrame:
    """The original-protocol rows whose follow rates or returns differ from the as-applied."""
    cols = FOLLOW + MONEY + ["returns_status"]
    a = t4[t4["protocol"] == AS_APPLIED].set_index(["date", "participant_id"])[cols]
    o = t4[t4["protocol"] == ORIGINAL].set_index(["date", "participant_id"])
    same = ((a == o[cols]) | (a.isna() & o[cols].isna())).all(axis=1)
    return o[~same.reindex(o.index)].reset_index()[t4.columns]


def plot(t4, bench, done, exact, pending, late, path):
    t4 = t4[t4["protocol"] == AS_APPLIED]
    x_labels = ["Start\n(cash)"] + [f"Day {n} close\n{day_label(d)}" for n, d in done]
    accounts = []
    for p in sorted(t4["participant_id"].unique(), key=lambda p: int(p[1:])):
        g = t4.loc[t4["participant_id"] == p, "group"].iloc[0]
        v = t4[(t4["participant_id"] == p) & (t4["returns_status"] == "done")]["account_value"]
        accounts.append((p, g, list(v)))
    for b in (FOLLOW_ALL, VOO):
        accounts.append((b, "benchmark", list(bench.loc[bench["account"] == b, "account_value"])))
    data = pd.DataFrame(
        [
            {
                "x": i,
                "session": "start" if i == 0 else done[i - 1][1],
                "label": lab.replace("\n", " "),
                "account": a,
                "group": g,
                "account_value": y,
                "pnl_total": round(y - CAPITAL, 2),
            }
            for a, g, vals in accounts
            for i, (lab, y) in enumerate(zip(x_labels, [CAPITAL, *vals], strict=False))
        ]
    )
    title = f"Pilot accounts, n = 6: {span(done)}"
    sub = (
        "Account value at each close. Solid = recommendation group, dashed = control; "
        "VOO bought at the Day 1 open"
    )
    fig, ax = figure(title, sub)
    ends, xs = {}, range(len(x_labels))
    for a, g, vals in accounts:
        y = [CAPITAL, *vals]
        style = {"benchmark": "-", "recommendation": "-", "control": "--"}[g]
        lw, z = (4.0, 2) if a == FOLLOW_ALL else (2.0, 3)
        ax.plot(xs[: len(y)], y, ls=style, lw=lw, color=PILOT_COLOR[a], marker="o", ms=8, zorder=z)
        tag = {"recommendation": " rec.", "control": " control", "benchmark": ""}[g]
        ends[f"{a}{tag}  ${y[-1]:,.0f}"] = (len(y) - 1, y[-1], PILOT_COLOR[a])
    verb = "holds" if len(exact) == 1 else "hold"
    notes = [f"{', '.join(exact)} {verb} the follow-all book: line on Follow-all"] if exact else []
    notes += [
        f"{late_note(x)} and was applied at the open by the team's decision\n"
        "    (the original protocol leaves it out: see P0-3)"
        for x in late
    ]
    notes += [f"Day {n} ({day_label(d)}): results pending" for n, d in pending]
    vals = data["account_value"]
    lo, hi = vals.min(), vals.max()
    gap = max(hi - lo, 1.0) * 0.045
    label_line_ends(ax, ends, gap)
    text_lines = sum(x.count("\n") + 1 for x in notes)
    ax.set_ylim(lo - max(3, 1.5 + text_lines) * gap, max(hi, lo + gap * len(ends)) + 2 * gap)
    last = len(x_labels) - 1
    ax.set_xlim(-0.2, -0.2 + (last + 0.2) / (1 - 0.18))
    ax.set_xticks(list(xs), x_labels)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_ylabel("Account value")
    handles = [Line2D([], [], color=TEXT_2, ls=s, lw=2) for s in ("-", "--")]
    ax.legend(handles, ["Recommendation group", "Control group"], loc="upper left", frameon=False)
    if notes:
        ax.text(0.01, 0.02, "\n".join(notes), transform=ax.transAxes, color=TEXT_2, fontsize=12)
    save(fig, path, data)


# ---------------------------------------------------------------- group level (slides, report)


def group_table(t4: pd.DataFrame, bench: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """T4-group: per session, each group's mean over its participants (as applied), then the
    benchmarks. Replies are counted over the group (pending: no reply yet while the deadline has
    not passed or the replies are not recorded); a reply the team ruled on time counts as by
    09:25. F and D are means of the rates after the open
    when the session has results, else of the planned rates (previous close) of the
    participants whose book is known. Follow-all's F and D are 100% by definition; VOO has
    none, and neither benchmark replies."""
    a = t4[t4["protocol"] == AS_APPLIED]
    rows = []
    for s in sessions.itertuples():
        today = a[a["date"] == s.date]
        b = bench[bench["date"] == s.date].set_index("account") if len(bench) else pd.DataFrame()
        base = {"date": s.date, "day": s.day, "results": s.results}
        for g in GROUPS:
            x = today[today["group"] == g]
            done = x[x["returns_status"] == "done"]
            if s.results == "in":
                f, basis = done[["F", "D"]].mean(), "after the open (as applied)"
            else:
                f = x[["F_planned", "D_planned"]].mean().set_axis(["F", "D"])
                basis = "planned (previous close)" if x["F_planned"].notna().any() else "pending"
            # a reply the team ruled on time (on_time_overrides.csv) counts as by 09:25 here
            on_time = x["replied_before_0925"].astype("Float64").mask(x["on_time_override"], 1.0)
            share = on_time.mean()
            rows.append(
                base
                | {
                    "row": GROUP_ROW[g],
                    "n": len(x),
                    "replies_recorded": int(x["replied"].fillna(False).sum()),
                    "replied_by_0925": int(on_time.sum()),
                    "pending": int(on_time.isna().sum()),
                    "share_replied_by_0925": float(share) if pd.notna(share) else np.nan,
                    "F": f["F"],
                    "D": f["D"],
                    "follow_basis": basis,
                    "account_value": done["account_value"].mean() if len(done) else np.nan,
                    "pnl_total": done["pnl_total"].mean() if len(done) else np.nan,
                }
            )
        for acct in (FOLLOW_ALL, VOO):
            by_def = 1.0 if acct == FOLLOW_ALL else np.nan
            rows.append(
                base
                | {
                    "row": acct,
                    "F": by_def,
                    "D": by_def,
                    "follow_basis": "by definition" if acct == FOLLOW_ALL else "n/a",
                    "account_value": b["account_value"].get(acct, np.nan) if len(b) else np.nan,
                    "pnl_total": b["pnl_total"].get(acct, np.nan) if len(b) else np.nan,
                }
            )
    counts = ["n", "replies_recorded", "replied_by_0925", "pending"]
    out = pd.DataFrame(rows).reindex(columns=GROUP_COLS).astype(dict.fromkeys(counts, "Int64"))
    return out.round(
        {"F": 4, "D": 4, "share_replied_by_0925": 4, "account_value": 2, "pnl_total": 2}
    )


def fmt_rate(v: float, basis: str) -> str:
    """A T4-group follow rate as its basis has it."""
    if basis == "by definition":
        return "100% (by definition)"
    if basis == "pending" or pd.isna(v):
        return basis if basis == "pending" else ""
    return pct(v) + (" (planned)" if basis.startswith("planned") else "")


def fmt_group(gt: pd.DataFrame) -> pd.DataFrame:
    """T4-group for markdown: one line per session and row."""
    rows = []
    for r in gt.itertuples():
        group = r.row in GROUP_ROW.values()
        if group:
            replies = f"{r.replied_by_0925}/{r.n - r.pending}" if r.n > r.pending else ""
            replies += f" ({r.pending} pending)" if 0 < r.pending < r.n else ""
            replies = replies or "pending"
        else:
            replies = ""
        later = "pending" if r.results != "in" else ""
        rows.append(
            {
                "session": f"Day {r.day} ({day_label(r.date)})",
                "row": r.row,
                "replied by 09:25": replies,
                "F (by size)": fmt_rate(r.F, r.follow_basis),
                "D (direction)": fmt_rate(r.D, r.follow_basis),
                "account value": f"${r.account_value:,.2f}" if pd.notna(r.account_value) else later,
                "total P&L": money(r.pnl_total) if pd.notna(r.pnl_total) else later,
            }
        )
    return pd.DataFrame(rows)


GROUP_TABLE_NOTE = """\
Group rows are means over the group's participants (as applied). Replied by 09:25 = participants
whose reply came at or before 09:25 / participants whose status is known (a missing reply is
"no" once the deadline has passed and the replies are recorded; pending before). F = share of
the recommended portfolio's size held, D = share of the recommended names held on the
recommended side, both after the open's trades; "(planned)" = a session without results yet:
the book the replies ask for, valued at the previous close. Follow-all holds the recommended
book (F = D = 100% by definition) and does not reply; VOO ($20,000 bought at the Day 1 open)
has no follow rate or reply (blank). Account value at the session's close; total P&L =
account value - $20,000."""


NUMBER = {1: "one", 2: "two", 3: "three"}


def ruled_notes(ruled: list[dict]) -> list[str]:
    """The team's on-time rulings in group words: "One recommendation-group reply on Day 1
    arrived after the 09:30 open and counts as on time by the team's decision." """
    count: dict[tuple, int] = {}
    for r in ruled:
        key = (r["day"], r["group"], r["when"])
        count[key] = count.get(key, 0) + 1
    return [
        f"{NUMBER.get(k, str(k)).capitalize()} {g}-group repl{'y' if k == 1 else 'ies'} on Day "
        f"{n} arrived {when} and count{'s' if k == 1 else ''} as on time (replied by 09:25) by "
        "the team's decision."
        for (n, g, when), k in sorted(count.items())
    ]


def group_answer(gt: pd.DataFrame, done: list, pending: list, ruled: list[dict]) -> str:
    """The two-sentence slide answer, group means only."""
    rec_row, ctl_row = GROUP_ROW["recommendation"], GROUP_ROW["control"]
    g = gt[gt["row"].isin([rec_row, ctl_row])]
    res = g[g["results"] == "in"]
    n_rec = int(g.loc[g["row"] == rec_row, "n"].max())
    n_ctl = int(g.loc[g["row"] == ctl_row, "n"].max())

    def per_day(row: str, col: str) -> str:
        return " / ".join(pct(v) for v in res.loc[res["row"] == row, col])

    def replies(x: pd.DataFrame) -> str:
        known = int((x["n"] - x["pending"]).sum())
        return f"{int(x['replied_by_0925'].sum())} of {known}"

    later = []
    for n, d in pending:
        x = g[g["date"] == d]
        got = int(x["replies_recorded"].sum())
        part = f"Day {n} ({day_label(d)}), so far: {got} of {int(x['n'].sum())} replies recorded"
        if got:
            part += f", {replies(x)} by 09:25"
        if (x["follow_basis"] != "pending").any():
            f = x.set_index("row")["F"]
            part += (
                f", planned F {pct(f[rec_row])} for the recommendation group and "
                f"{pct(f[ctl_row])} for the control group"
            )
        later.append(part)
    if not done:
        return f"No session has results yet. {'; '.join(later)}."
    days = " / ".join(f"Day {n}" for n, _ in done)
    by_team = {n: sum(r["day"] == n for r in ruled) for n, _ in done}
    on_time = ", ".join(
        f"{replies(res[res['date'] == d])} on Day {n}"
        + (f" ({NUMBER.get(by_team[n], by_team[n])} by the team's decision)" if by_team[n] else "")
        for n, d in done
    )
    s1 = (
        f"Over {span(done)}, as applied, the recommendation group ({n_rec} participants) held on "
        f"average {per_day(rec_row, 'F')} of the recommended portfolio by size ({days}; "
        f"{per_day(rec_row, 'D')} of the recommended names on the recommended side), the control "
        f"group ({n_ctl}) {per_day(ctl_row, 'F')}; replies by 09:25: {on_time}"
        + (f"; {'; '.join(later)}." if later else ".")
    )
    last_n, last_date = done[-1]
    end = gt[gt["date"] == last_date].set_index("row")

    def acct(row: str) -> str:
        return f"${end.at[row, 'account_value']:,.2f} ({money(end.at[row, 'pnl_total'])})"

    s2 = (
        f"At the Day {last_n} close the mean account value (total P&L) was {acct(rec_row)} for the "
        f"recommendation group and {acct(ctl_row)} for the control group, against "
        f"{acct(FOLLOW_ALL)} for following every recommendation and {acct(VOO)} for VOO."
    )
    return f"{s1} {s2}"


def plot_groups(gt: pd.DataFrame, done: list, pending: list, path: Path) -> None:
    """F4: the groups' mean account value and the benchmarks' at each close, from the start."""
    x_labels = ["Start\n(cash)"] + [f"Day {n} close\n{day_label(d)}" for n, d in done]
    res = gt[gt["results"] == "in"]
    n = gt.groupby("row")["n"].max()
    lines = {  # row -> (color, style, width, z-order)
        GROUP_ROW["recommendation"]: (PILOT_COLOR["recommendation"], "-", 2.5, 4),
        GROUP_ROW["control"]: (PILOT_COLOR["control"], "--", 2.5, 4),
        FOLLOW_ALL: (PILOT_COLOR[FOLLOW_ALL], "-", 3.5, 3),
        VOO: (PILOT_COLOR[VOO], "-", 2.5, 2),
    }
    data = pd.DataFrame(
        [
            {
                "x": i,
                "session": "start" if i == 0 else done[i - 1][1],
                "label": lab.replace("\n", " "),
                "line": row,
                "n": n.get(row, np.nan),
                "account_value": y,
                "pnl_total": round(y - CAPITAL, 2),
            }
            for row in lines
            for i, (lab, y) in enumerate(
                zip(x_labels, [CAPITAL, *res.loc[res["row"] == row, "account_value"]], strict=True)
            )
        ]
    )
    k = len(done)
    n_rec, n_ctl = (int(n[GROUP_ROW[g]]) for g in GROUPS)
    end = ", pilot complete" if done and done[-1][1] == LAST_DAY else " so far"
    fig, ax = figure(
        f"Pilot accounts by group: {span(done)}",
        f"Mean account value at each close, as applied; {n_rec} + {n_ctl} participants; "
        f"{k} trading day{'s' if k != 1 else ''}{end}",
    )
    ends, xs = {}, list(range(len(x_labels)))
    for row, (color, ls, lw, z) in lines.items():
        y = list(data.loc[data["line"] == row, "account_value"])
        ax.plot(xs, y, ls=ls, lw=lw, color=color, marker="o", ms=8, zorder=z, label=row)
        ends[f"{row}  {usd(y[-1])}"] = (xs[-1], y[-1], color)
    lo, hi = data["account_value"].min(), data["account_value"].max()
    gap = max(hi - lo, 1.0) * 0.06
    label_line_ends(ax, ends, gap)
    notes = [f"Day {m} ({day_label(d)}): results after its close" for m, d in pending]
    ax.set_ylim(lo - (2 + len(notes)) * gap, max(hi, lo + gap * len(ends)) + 4 * gap)
    ax.set_xlim(-0.2, -0.2 + (xs[-1] + 0.2) / (1 - 0.25))
    ax.set_xticks(xs, x_labels)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_ylabel("Account value")
    ax.legend(loc="upper left", frameon=False, ncol=2)
    if notes:
        ax.text(0.01, 0.02, "\n".join(notes), transform=ax.transAxes, color=TEXT_2, fontsize=12)
    save(fig, path, data)


def verify_groups(root: Path, gt: pd.DataFrame, t4_file: Path, groups: dict) -> list[str]:
    """T4-group recomputed by another path: account values and total P&L from the state files'
    raw JSON (each group's participants, ENGINE for follow-all, VOO), follow rates from the
    per-participant CSV as written. Returns the mismatches."""
    t4 = pd.read_csv(t4_file)
    t4 = t4[t4["protocol"] == AS_APPLIED]
    bad = []
    for r in gt.itertuples():
        g = next((k for k, v in GROUP_ROW.items() if v == r.row), None)
        x = t4[(t4["date"] == r.date) & (t4["group"] == g)]
        cols = ("F", "D") if r.results == "in" else ("F_planned", "D_planned")
        want = {"F": x[cols[0]].mean(), "D": x[cols[1]].mean()} if g else {}
        if r.results == "in":
            st = json.loads((root / "pilot" / "state" / f"{r.date}.json").read_text())
            accts = (
                [p for p, gg in groups.items() if gg == g and p in st]
                if g
                else [{FOLLOW_ALL: "ENGINE", VOO: "VOO"}[r.row]]
            )
            for c, k in (("account_value", "equity"), ("pnl_total", "pnl_total")):
                want[c] = np.mean([st[a][k] for a in accts])
        for c, v in want.items():
            got = getattr(r, c)
            tol = 0.005 if c in ("account_value", "pnl_total") else 1e-4
            if not (pd.isna(v) and pd.isna(got)) and not abs(got - v) <= tol:
                bad.append(f"Day {r.day} {r.row}: {c} {got}, recomputed {v}")
    return bad


def planned_gap(t4: pd.DataFrame) -> str | None:
    """How far the planned rates (previous close) fall from the as-applied ones (after the open)
    on the participant-sessions with results, each and as group means."""
    a = t4[(t4["protocol"] == AS_APPLIED) & (t4["returns_status"] == "done")]
    a = a.dropna(subset=["F_planned"])
    if a.empty:
        return None
    means = a.groupby(["date", "group"])[["F", "F_planned", "D", "D_planned"]].mean()
    gap = {
        c: ((a[f"{c}_planned"] - a[c]).abs().max(), (means[f"{c}_planned"] - means[c]).abs().max())
        for c in ("F", "D")
    }
    return (
        f"Planned follow rates (the replies' targets at the previous close) against the as-applied "
        f"ones (after the open) on the {len(a)} participant-sessions with results: F within "
        f"{gap['F'][0]:.2%} each and {gap['F'][1]:.2%} as group means, D within "
        f"{gap['D'][0]:.2%} and {gap['D'][1]:.2%} (absolute, in percentage points); the size of "
        "a session's planned F and D error until its results are in."
    )


def scan_terms(roster_file: Path) -> tuple[dict[str, re.Pattern], re.Pattern]:
    """({kind: pattern} of the roster's first names, outside participants and team members
    apart, and of its email addresses; the participant-id pattern). Whole words, any case."""
    r = pd.read_csv(roster_file, dtype=str).fillna("")
    terms = {
        "outside participants' names": r.loc[r["stratum"] != "team", "first_name"],
        "team members' names": r.loc[r["stratum"] == "team", "first_name"],
        "email addresses": r["email"],
    }
    pats = {}
    for kind, ts in terms.items():
        alt = "|".join(re.escape(t.strip()) for t in ts if t.strip())
        if alt:
            pats[kind] = re.compile(rf"(?<![A-Za-z0-9])(?:{alt})(?![A-Za-z0-9])", re.I)
    return pats, id_pattern([p for p in r["participant_id"] if p])


def id_pattern(ids) -> re.Pattern:
    """A participant id as a word ("P3"), not a task id ("P1-2")."""
    return re.compile(rf"\b(?:{'|'.join(re.escape(p) for p in ids)})\b(?!-\d)")


def scan(text: str, pats: dict, id_re: re.Pattern) -> dict[str, int]:
    """Hit counts (never the hits) of each kind of name, email and the participant ids."""
    return {k: len(p.findall(text)) for k, p in pats.items()} | {
        "participant ids": len(id_re.findall(text))
    }


def text_of(path: Path) -> str:
    """A file's text; of a PNG, its text chunks (its drawn text comes from the CSV beside it
    and fixed labels, and its compressed pixels would match short ids by chance)."""
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG"):
        return data.decode("latin-1")
    out, i = [], 8
    while i + 8 <= len(data):
        n, kind = int.from_bytes(data[i : i + 4], "big"), data[i + 4 : i + 8]
        body = data[i + 8 : i + 8 + n]
        if kind in (b"tEXt", b"iTXt"):
            out.append(body.decode("latin-1"))
        elif kind == b"zTXt":
            key, _, rest = body.partition(b"\0")
            out.append(key.decode("latin-1") + zlib.decompress(rest[1:]).decode("latin-1"))
        i += 12 + n
    return "\n".join(out)


def privacy_scan(roster_file: Path, own: dict[str, str]) -> tuple[dict, dict]:
    """(hits in this script's group-level outputs ``own`` = {name: text}, hits in every other
    file under figures/, tables/ and sections/ by file), counts only."""
    pats, id_re = scan_terms(roster_file)
    mine = {k: scan(t, pats, id_re) for k, t in own.items()}
    others = {}
    for sub in ("figures", "tables", "sections"):
        for f in sorted(out_dir(sub).rglob("*")):
            name = str(f.relative_to(out_dir()))
            if f.is_file() and name not in own:
                hits = scan(text_of(f), pats, id_re)
                if any(hits.values()):
                    others[name] = hits
    return mine, others


def scan_text(mine: dict, others: dict) -> str:
    total = {k: sum(h[k] for h in mine.values()) for k in next(iter(mine.values()))}
    own = (
        f"In this task's {len(mine)} outputs ({', '.join(sorted(mine))}): "
        + ", ".join(f"{v} {k}" for k, v in total.items())
        + "."
    )
    if not others:
        return own + " No other file in figures/, tables/ or sections/ has a hit."
    rest = "; ".join(
        f"{f}: " + ", ".join(f"{v} {k}" for k, v in h.items() if v) for f, h in others.items()
    )
    return f"{own} Elsewhere in figures/, tables/ and sections/ (other tasks' files): {rest}."


def commit_of() -> str:
    git = ["git", "-C", str(ROOT)]
    head = subprocess.run([*git, "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    dirty = subprocess.run(
        [*git, "status", "--porcelain", "--", "scripts/final", "scripts/field_eval"],
        capture_output=True,
        text=True,
    )
    return head.stdout.strip() + (" (with uncommitted changes)" if dirty.stdout.strip() else "")


RECONCILED = (
    "Ledger arithmetic reconciles for every account and session: cash + sum(shares x close) = "
    "equity; each position's value, gross, the day's and total P&L; every trade's cost; cash "
    "after the fills, costs and borrow; positions = previous positions + trades; VOO's P&L."
)
#: The definitions both the group-level and the per-participant sections state.
DEFINITIONS = [
    "Account value at the open = the previous close's cash + the previous positions at this "
    "session's official open. A weight w is a position after the open's trades, valued at the "
    "open, signed, divided by that account value. Opening prices come from the state file's "
    "positions and fills (the same official open for every account).",
    "Recommended weights are the follow-all account's (ENGINE's) positions after the open "
    "divided by its own account value at the open, not recs/<D>.csv's weight column (those are "
    "sized at the previous close for a fresh $20,000). The recommended names are the stocks "
    "ENGINE holds after the open, checked against recs/<D>.csv.",
    "F = sum over recommended names of min(|w_user|, |w_rec|) where the sides agree, divided by "
    "sum |w_rec|; D = share of recommended names held on the recommended side, any size; "
    "exact_follow = share of recommended names held on that side with exactly the follow-all "
    "account's number of shares after the open; partial_follow = on that side with another "
    "number (D = exact + partial; the protocol's 'partial follows counted separately'); "
    "off-list exposure = sum |w_user| over names not recommended that session. All are also "
    "computed for the control group, as a measure of contamination.",
    "Planned F, D and exact_follow, for a session without results yet (no state file): the "
    "same formulas on the book the participant's decision rows ask for (the previous positions, "
    "each stock with a whole-share target set to it; a participant without a reply keeps the "
    "previous positions once the deadline has passed), valued at the previous close: "
    "recs/<D>.csv's reference prices over the previous close's account value, against the "
    "recommended book there (recs' shares over the follow-all account's previous account "
    "value). An operator's cut to the position limit, a stock without an opening bar and the "
    "overnight move are what can separate them from the as-applied rates (Checks: how far).",
    "A reply's time is the latest submitted_at_et of the participant's rows for the session, at "
    "minute resolution; only its leading date and time is read. 'Before 09:25' and 'before "
    "09:30' mean at or before that minute.",
    "Decision minutes = reply time - the email's send time. Send times come from "
    "pilot/email_sent_at.csv (to the second: the arrival time of a team member's copy) for the "
    "sessions it lists, unless the operator's pilot/sent_times.csv (to the minute) has the "
    "session more than a minute away: the two then conflict and the operator's time is used; "
    "a session in neither file falls back on NOTES.txt, whose '21:4x' is read as 21:45 and "
    "'~17:40' as 17:40, flagged approximate (send_time_approx). A reply counts as before the "
    "send only in an earlier minute than the send's; a negative value is kept, not clipped.",
    "Before a session's 09:25 deadline (as of the run time, --as-of), and after it while the "
    "session's decisions file does not exist yet (the replies not recorded), a participant "
    "without a reply is pending; after it, with the file there, no decision row means no reply: "
    "replied, parsed and used_no_change are 'no' and the ledger keeps yesterday's positions.",
    "Returns are ledger.py's: account value = equity at the official close, P&L day = change "
    "from the previous close (Day 1: from $20,000), costs = that session's trade costs and "
    "borrow. gap_vs_follow_all = account value - the follow-all account's at the same close "
    "(= the difference in total P&L). VOO = ledger.py's fractional $20,000 bought at the Day 1 "
    "open, held, without costs.",
]
ASSUMPTIONS = [
    "Groups come from roster.csv (participant_id -> group only); n = 3 per group, summaries are "
    "descriptive (n, mean, median, min, max), no tests.",
    *DEFINITIONS,
    "Minutes left before the open = the session's 09:30 - the reply time (negative = after the "
    "open).",
    "replied = the participant has decision rows for the session.",
    "parsed = the participant has decision rows, each with a whole-share target or a 'no change', "
    "and deviations.csv records no parsing or form problem for them that session.",
    "capped_or_adjusted = a decision's target differs from the shares held after that "
    "session's trades in state/<D>.json, or NOTES.txt records an order the operator cut to the "
    "position limit (assigned to the latest session up to the note's date in which the "
    "participant targeted the cut count).",
    "used_no_change = a decision row reading 'no change' (or without a stock).",
    "Two versions of the follow rates and returns (T4's protocol column). as_applied = the "
    "ledger's accounts: a late reply the team applied anyway counts as the ledger applied it. "
    "original_protocol = PILOT_PROTOCOL.md as fixed on 2026-11-18: decision rows submitted "
    "after 09:30 are left out and the participant keeps the previous session's positions. An "
    "account is replayed with ledger.py's rules (fills at the open, its cost formulas, borrow on "
    "the shorts' close value, valued at the close) on the prices the state files record, from "
    "Day 1 on, so later sessions apply their on-time targets (absolute share counts, as "
    "written) to the replayed positions; a price the state files lack leaves that account's "
    "original-protocol returns blank ('not replayed'), never guessed. The protocol flags and "
    "timing are the same in both: a late reply is 'no' before 09:25 / 09:30 either way. The "
    "follow-all account and VOO are the same under both. Planned rates: as applied only.",
    "'All sessions' in the group summary, participants and benchmarks alike: the mean over "
    "the sessions for the flags (share), timing, follow rates and the follow-all book's gross "
    "at the open; the last session's account value, total P&L, total costs and gap; no value "
    "for pnl_day and costs (per session only).",
]
#: What the group-level sections (slides, report) assume, before the shared definitions.
GROUP_ASSUMPTIONS = [
    "Group means only: a group's row is the plain mean of its participants' values that session "
    "(roster.csv: participant_id -> group; 3 per group); no median, range, participant row or "
    "label is shown for the slides or the report (they stay in the git-ignored pilot_private/). "
    "Descriptive only, no tests.",
    "As applied: the ledger's accounts (state/<D>.json), late replies the team applied "
    "included. A reply the team ruled on time (pilot/on_time_overrides.csv) counts as replied by "
    "09:25 and 09:30 here; pilot_private/ keeps its arrival time and flags the override. Its "
    "decision time stays its arrival time.",
    "Replied by 09:25 = the group's participants whose reply came at or before 09:25 of the "
    "session, over those whose status is known (pending ones left out). Decision times appear "
    "only as the check that none is negative: with three per group, a group's shortest or "
    "longest would be one participant's.",
    "Follow-all follows every recommendation with the same fills and costs: its F and D are "
    "100% by definition, and it does not reply. VOO has no follow rate or reply (blank).",
    "F4 plots the rows' account values at each close with results, from the $20,000 start; a "
    "session's point appears once its state file (results, after its close) exists.",
    *DEFINITIONS,
]


def bullets(items: list[str]) -> str:
    return "\n".join(f"- {x}" for x in items) or "- none"


def protocol_means(summary: pd.DataFrame) -> pd.DataFrame:
    """Both protocols' group means over all sessions: follow rates, total P&L and gap."""
    keep = ["F", "D", "exact_follow", "partial_follow", "pnl_total", "gap_vs_follow_all"]
    s = summary[(summary["date"] == "all") & summary["group"].isin(GROUPS)]
    s = s[s["metric"].isin(keep)]
    out = s.pivot_table(index=["protocol", "group"], columns="metric", values="mean", sort=False)
    out = out.reindex(columns=keep)
    for c in keep[:4]:
        out[c] = out[c].map(pct)
    for c in keep[4:]:
        out[c] = out[c].map(lambda v: f"{v:,.2f}" if pd.notna(v) else "")
    return out.reset_index()


def write_section(path: Path, res: dict, summary, done, pending, as_of, cmd, runtime) -> str:
    t4, bench = res["t4"], res["bench"]
    answer = slide_answer(t4, bench, done, res["late_applied"])
    b = bench.copy()
    if len(b):
        b["date"] = b["day"].map(lambda n: f"Day {n}")
        b = b.drop(columns="day").rename(columns={"date": "session"})
        for c in ("account_value", "pnl_day", "pnl_total", "costs", "costs_total"):
            b[c] = b[c].map(lambda v: f"{v:,.2f}")
        b["gross_at_open"] = b["gross_at_open"].map(lambda v: f"{v:.1%}" if pd.notna(v) else "")
    s = res["sessions"].copy()
    for c in ("send_time_used", "emails_written (file time)", "earliest_reply"):
        s[c] = s[c].map(lambda v: f"{v:%Y-%m-%d %H:%M}" if pd.notna(v) else "")
    diff = original_differences(t4)
    shown = ["day", "participant_id", "group", *FOLLOW, *MONEY, "returns_status"]
    original = (
        md_table(fmt_t4(diff)[shown])
        if len(diff)
        else "(none: no reply after 09:30 changed an account)"
    )
    stamp = f"Commit {commit_of()}; runtime {runtime:.1f} s."
    covered = f"results for {span(done)}" + (
        f"; decisions only (results pending) for {span(pending)}" if pending else ""
    )
    text = f"""# P0-3 Field pilot by participant (n = 6): {covered}

PRIVATE: git-ignored pilot_private/ only; never on a slide or in the report body, which show
group means only, as applied (sections/P0-3.md, R4.md). As of {as_of:%Y-%m-%d %H:%M} ET.
Descriptive only: three participants per group.

## Summary by participant, both protocols (not for the slides)

{answer}

## T4: protocol, decision time, follow rate and returns per participant and session

As applied (the ledger's accounts):

{md_table(fmt_t4(t4[t4["protocol"] == AS_APPLIED]))}

F is the share of the recommended portfolio's size held; D, exact_follow and partial_follow
are shares of the recommended names; off-list exposure is a fraction of the account value at the
open; minutes are from the email (decision_minutes) and to the 09:30 open
(minutes_left_before_open); money in dollars; gap_vs_follow_all = account value minus the
follow-all account's. Pending = no state file (results) or no reply yet before the deadline.

Original protocol (replies submitted after 09:30 left out, the previous positions kept; the
account replayed with ledger.py's rules from that session on). The participant-sessions whose
follow rates or returns differ from the as-applied; every other row of T4's original_protocol
version equals its as-applied row:

{original}

Group means over the sessions with results, both protocols (each participant's mean follow
rates; total P&L and gap at their last close):

{md_table(protocol_means(summary))}

Benchmarks (Follow-all follows every recommendation with the same fills and costs; VOO is
$20,000 bought at the Day 1 open; the same under both protocols):

{md_table(b) if len(b) else "(no session has results yet)"}

## Sessions

{md_table(s)}

## Checks

{bullets(res["checks"])}

## Data problems found

{bullets(res["problems"])}

## Assumptions

{bullets(ASSUMPTIONS)}

## Reproduce

```bash
{cmd}
```

{stamp} Outputs in results/final/pilot_private/: this file, P0-3_T4_follow_and_timing.csv,
P0-3_group_summary.csv, P0-3_positions.csv, P0-3_decisions.csv,
figures/F4_pilot_accounts_by_participant.png (+ tables/ its CSV).
"""
    path.write_text(text)
    return answer


#: Stands for the privacy scan's result in the group sections until the scan has read them.
SCAN = "<<privacy scan>>"


def negative_check(t4: pd.DataFrame, sessions: pd.DataFrame) -> str:
    """R4's check: no decision time is negative with the exact send times. Counts only: with
    three per group a group's shortest time would be one participant's (pilot_private/ has
    them)."""
    a = t4[(t4["protocol"] == AS_APPLIED) & t4["group"].isin(GROUPS)]
    a = a.dropna(subset=["decision_minutes"])
    if a.empty:
        return "No decision time yet."
    neg = a[a["decision_minutes"] < 0]
    days = sorted(set(a["day"]))
    over = f"{len(a)} replies over Day{'s' if len(days) > 1 else ''} {', '.join(map(str, days))}"
    verdict = (
        f"No decision time is negative ({over})"
        if neg.empty
        else f"Negative decision times (a reply before the send): {len(neg)} of the {over} (on "
        f"Day{'s' if neg['day'].nunique() > 1 else ''} "
        + ", ".join(map(str, sorted(set(neg["day"]))))
        + ")"
    )
    used = sessions[sessions["date"].isin(set(a["date"]))]
    what = {
        EXACT: f"pilot/{EXACT} (a team member's inbox, to the second)",
        OPERATOR: f"pilot/{OPERATOR} (the operator's, to the minute)",
        NOTED: "NOTES.txt (approximate)",
    }
    sources = "; ".join(
        f"Day{'s' if len(g) > 1 else ''} {', '.join(map(str, g['day']))} from {what.get(src, src)}"
        for src, g in used.groupby("send_time_source", sort=False)
    )
    conflicts = "".join(
        f" Day {r.day}: {EXACT}'s {r.send_time_not_used:%H:%M:%S} conflicts with the operator's "
        f"{r.send_time_used:%H:%M}, which is used."
        for r in used.itertuples()
        if pd.notna(r.send_time_not_used)
    )
    return f"{verdict}. Send times: {sources}.{conflicts}"


def group_sections(res, gt, checks, problems, done, pending, as_of, cmds, runtime) -> dict:
    """{path under results/final: text} of P0-3.md and R4.md, group-level only; SCAN stands for
    the privacy scan's result. R4.md gives the negative-time check its own heading."""
    answer = group_answer(gt, done, pending, res["ruled"])
    negative = negative_check(res["t4"], res["sessions"])
    table = md_table(fmt_group(gt))
    note = " ".join([GROUP_TABLE_NOTE, *ruled_notes(res["ruled"])])
    s = res["sessions"]
    sessions = pd.DataFrame(
        {
            "session": [f"Day {r.day} ({day_label(r.date)})" for r in s.itertuples()],
            "results": s["results"],
            "email sent (ET)": [
                f"{v:%Y-%m-%d %H:%M{':%S' if src == EXACT else ''}}" if pd.notna(v) else "unknown"
                for v, src in zip(s["send_time_used"], s["send_time_source"], strict=True)
            ],
            "send time from": s["send_time_source"],
            "replies recorded": s["replies_recorded"],
            "replies before the send": s["n_replies_before_send"],
        }
    )
    covered = f"results for {span(done)}" + (
        f"; replies only (results pending) for {span(pending)}" if pending else ""
    )
    stamp = f"Commit {commit_of()}; runtime {runtime:.1f} s; as of {as_of:%Y-%m-%d %H:%M} ET."
    privacy = (
        "Group means only, as applied (the team's ruling); participant-level outputs are in the "
        "git-ignored results/final/pilot_private/."
    )
    nxt = pending[0] if pending else None
    rerun = (f"Day {nxt[0]} ({day_label(nxt[1])}): " if nxt else "The next session: ") + (
        "after its 09:25 deadline, once the operator has copied the replies into "
        "pilot/decisions/<D>.csv and the send time is in pilot/sent_times.csv or "
        "pilot/email_sent_at.csv (else NOTES.txt's approximate time is used and flagged), rerun "
        "the one command below: it adds the "
        "session's replies by 09:25 and planned F and D (previous close) to T4-group and checks "
        "its decision times. After the close and the ledger run (pilot/state/<D>.json) the same "
        "command replaces the planned rates with the as-applied ones and adds the session's close "
        "to F4."
    )
    outputs = (
        "results/final/tables/R4_T4_group.csv, results/final/figures/F4_pilot_accounts.png (+ "
        "tables/F4_pilot_accounts.csv), sections/P0-3.md and R4.md"
    )
    moved = (
        "Per participant, in results/final/pilot_private/ only: P0-3_T4_follow_and_timing.csv "
        "(both protocols), P0-3_group_summary.csv (median, min, max; both protocols), "
        "P0-3_positions.csv, P0-3_decisions.csv, P0-3_private.md (the per-participant section: "
        "T4, the original-protocol rows, the problems by participant) and "
        "figures/F4_pilot_accounts_by_participant.png (+ tables/ its CSV). Round 1's "
        "per-participant tables/P0-3_T4_follow_and_timing.csv and tables/P0-3_group_summary.csv "
        "are deleted from tables/ on every run; figures/F4_pilot_accounts.png and "
        "tables/F4_pilot_accounts.csv are now the group-level versions."
    )
    hidden = len(res["problems"]) - len(problems)
    problem_list = problems + (
        [f"{hidden} participant-level notes: pilot_private/P0-3_private.md"] if hidden else []
    )
    p03 = f"""# P0-3 Field pilot by group: {covered}

{privacy} Descriptive only: three participants per group.

## Slide answer

{answer}

## T4-group: per session, group means and the benchmarks

{table}

{note}

## Sessions

{md_table(sessions)}

## Checks

{bullets([negative, *checks])}

## Data problems found

{bullets(problem_list)}

## Assumptions

{bullets(GROUP_ASSUMPTIONS)}

## Reproduce

```bash
{cmds["run"]}
```

{stamp} Outputs: {outputs}. {moved}
"""
    r4 = f"""# R4: the pilot by group, with the exact send times ({covered})

{privacy}

**Answer.** {answer}

## T4-group

{table}

{note}

CSV: `results/final/tables/R4_T4_group.csv`. Figure: `results/final/figures/F4_pilot_accounts.png`
(its data: `tables/F4_pilot_accounts.csv`).

## Decision times with the exact send times

{negative}

## Checks

{bullets(checks)}

## Rerun at 09:30 ET

{rerun}

```bash
{cmds["rerun"]}
```

## Moved to pilot_private/

{moved}

## Assumptions

{bullets(GROUP_ASSUMPTIONS)}

## Reproduce

```bash
{cmds["run"]}
```

{stamp} Code: scripts/final/p0_3_pilot.py. Outputs: {outputs}.
"""
    return {"sections/P0-3.md": p03, "sections/R4.md": r4}


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pilot-root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--as-of", default=None, help="'YYYY-MM-DD HH:MM' ET (default: now)")
    args = ap.parse_args()
    as_of = (
        pd.Timestamp(args.as_of)
        if args.as_of
        else pd.Timestamp.now(tz=TZ).tz_localize(None).floor("min")
    )
    res = analyse(args.pilot_root, as_of)
    t4, bench = res["t4"], res["bench"]
    sessions = res["sessions"]
    done = [(r.day, r.date) for r in sessions.itertuples() if r.results == "in"]
    pending = [(r.day, r.date) for r in sessions.itertuples() if r.results != "in"]
    cmds = {
        "run": " ".join(["python scripts/final/p0_3_pilot.py", *sys.argv[1:]]),
        "rerun": f"cd {ROOT} && .venv/bin/python scripts/final/p0_3_pilot.py "
        f"--pilot-root {args.pilot_root}",
    }

    # per participant: the git-ignored pilot_private/ only
    tables, private = out_dir("tables"), out_dir("pilot_private")
    t4_file = private / "P0-3_T4_follow_and_timing.csv"
    summary = group_summary(t4, bench)
    t4.to_csv(t4_file, index=False)
    summary.to_csv(private / "P0-3_group_summary.csv", index=False)
    res["positions"].to_csv(private / "P0-3_positions.csv", index=False)
    res["decisions"].to_csv(private / "P0-3_decisions.csv", index=False)
    plot(
        t4, bench, done, res["exact"], pending, res["late_applied"],
        private / "figures" / "F4_pilot_accounts_by_participant.png",
    )  # fmt: skip
    write_section(
        private / "P0-3_private.md", res, summary, done, pending, as_of, cmds["run"],
        time.time() - t0,
    )  # fmt: skip
    for name in LEGACY:
        (tables / name).unlink(missing_ok=True)

    # group level: the slides and the report
    gt = group_table(t4, bench, sessions)
    gt.to_csv(tables / "R4_T4_group.csv", index=False)
    plot_groups(gt, done, pending, out_dir("figures") / "F4_pilot_accounts.png")
    ids = id_pattern(res["groups"])
    mismatch = verify_groups(args.pilot_root, gt, t4_file, res["groups"])
    checks = [
        "T4-group recomputed by another path (account values and total P&L from the state "
        "files' raw JSON, follow rates from the per-participant CSV as written): "
        + (
            "every group mean and both benchmarks (follow-all = ENGINE, VOO) match the ledger's "
            "to the cent and the rates to 0.01 pp"
            if not mismatch
            else f"{len(mismatch)} mismatches: " + "; ".join(mismatch)
        )
    ]
    if gap := planned_gap(t4):
        checks.append(gap)
    checks += [c for c in res["checks"] if not ids.search(c)]
    checks.append(
        "Privacy scan (counts only, roster first names and emails, participant ids): " + SCAN
    )
    problems = [p for p in res["problems"] if not ids.search(p)]
    texts = group_sections(res, gt, checks, problems, done, pending, as_of, cmds, time.time() - t0)
    own = {
        k: text_of(out_dir() / k)
        for k in (
            "tables/R4_T4_group.csv",
            "tables/F4_pilot_accounts.csv",
            "figures/F4_pilot_accounts.png",
        )
    } | texts
    mine, others = privacy_scan(args.pilot_root / "pilot" / "roster.csv", own)
    if leaked := {k: h for k, h in mine.items() if any(h.values())}:
        for k in own:
            (out_dir() / k).unlink(missing_ok=True)
        raise SystemExit(f"privacy scan hits in the group-level outputs (deleted): {leaked}")
    line = scan_text(mine, others)
    for k, text in texts.items():
        (out_dir() / k).write_text(text.replace(SCAN, line))

    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(fmt_group(gt).to_string(index=False))
    print("\n" + group_answer(gt, done, pending, res["ruled"]) + "\n")
    for c in [negative_check(t4, sessions), *checks]:
        print("  check:", c.replace(SCAN, line))
    for p in problems:
        print("  problem:", p)
    print(
        f"  {len(res['problems']) - len(problems)} participant-level notes: "
        "results/final/pilot_private/P0-3_private.md"
    )
    print(
        f"wrote results/final/{{tables,figures,sections}} (group level) and pilot_private/ "
        f"({time.time() - t0:.1f} s)"
    )
    if mismatch:
        raise SystemExit("T4-group does not reproduce: see the checks above")


if __name__ == "__main__":
    main()
