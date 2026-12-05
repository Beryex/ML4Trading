"""R10 and R11-3: the field pilot's final group-level summary (R10) and its group comparison
(R11-3), from p0_3_pilot.py's outputs, the ledger's last state file and the frozen backtests.

    python scripts/final/r11_3_pilot_tests.py [--pilot-root <snapshot>/results/field_eval]

Run after p0_3_pilot.py on the same pilot root, once the pilot's last session (Fri 4 Dec 2026)
has results. Reads:
  results/final/tables/R4_T4_group.csv, F4_pilot_accounts.csv and sections/R4.md (that run's
  commit, runtime and command)
  results/final/pilot_private/P0-3_T4_follow_and_timing.csv, for group aggregates only
  <pilot-root>/pilot/roster.csv (participant_id -> group only) and pilot/state/<last day>.json
  runs/report/v29/backtest/daily.csv, runs/report/new/voo/backtest/daily.csv and
  results/final/tables/P1-2c_test_daily.csv (the same two series, checked equal)
Writes, group level only (no participant id, number, rank or label):
  results/final/sections/R10.md, sections/R11-3.md, tables/R11-3_pilot_tests.csv and
  tables/R10_follow_rates.csv (R10's mean follow rates, which r6_power.py reads)
Each participant's 6-day return stays in memory: only the group means, their difference, the
permutation p and the Welch interval leave it. p0_3_pilot's privacy scan (roster first names,
emails, participant ids) must find nothing in the four outputs, else none is written.
"""

from __future__ import annotations

import argparse
import itertools
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    LINEAR,
    METHODS,
    OUT,
    VOO_LABEL,
    md_table,
    out_dir,
    saved_backtest,
    saved_table,
)
from p0_3_pilot import (
    AS_APPLIED,
    CAPITAL,
    DEFAULT_ROOT,
    FOLLOW_ALL,
    GROUP_ROW,
    GROUP_TABLE_NOTE,
    GROUPS,
    LAST_DAY,
    OPEN,
    ORIGINAL,
    VOO,
    commit_of,
    day_label,
    fmt_group,
    privacy_scan,
    read_state,
    ruled_notes,
    scan_text,
    session_close,
    span,
)
from p1_2_controls import ALWAYS_VOO, AT_ZERO
from scipy import stats

#: Two splits' |difference of means| are tied within this (returns; a cent on one account
#: moves a group mean by 1.7e-7).
TIE_TOL = 1e-9
#: The pilot's length in sessions; the backtest's windows have the same.
H = 6
LEVEL = 0.95
MODEL_RUN, VOO_RUN = METHODS[LINEAR], METHODS[VOO_LABEL]
#: P1-2c's names for the same two test paths.
P12C = (LINEAR, AT_ZERO, ALWAYS_VOO)
REC, CTL = (GROUP_ROW[g] for g in GROUPS)
STAMP_RE = re.compile(r"Commit ([^;]+); runtime ([\d.]+) s; as of ([^.]+ ET)\.")
REPRO_RE = re.compile(r"## Reproduce\s+```bash\n(.+?)\n```", re.S)
NEG_RE = re.compile(r"## Decision times with the exact send times\s+(.+?)\n")
#: Stand for the privacy scan's result and the runtime until the outputs are written.
SCAN, RUNTIME = "<<privacy scan>>", "<<runtime>>"
#: R10's mean follow rates, group level (``follow_rates``); r6_power.py reads them.
FOLLOW_RATES = "R10_follow_rates.csv"
#: The participant-sessions a mean follow rate is over: all of a group's, or those with a reply.
ALL, REPLIED = "all", "with a reply"


# ---------------------------------------------------------------- statistics (pure)


def permutation_p(a, b, tol: float = TIE_TOL) -> tuple[float, float, int]:
    """(mean(a) - mean(b), exact two-sided p, number of splits) over every way to split the
    pooled values into groups the sizes of ``a`` and ``b``: p = the share of splits whose
    |difference of means| is at least the observed one (``tol`` absorbs float ties). With equal
    sizes each split's mirror has the same |difference|, so p is at least 2 / splits."""
    pooled = np.concatenate([np.asarray(a, float), np.asarray(b, float)])
    obs = float(np.mean(a) - np.mean(b))
    diffs = []
    for idx in itertools.combinations(range(len(pooled)), len(a)):
        mask = np.zeros(len(pooled), dtype=bool)
        mask[list(idx)] = True
        diffs.append(pooled[mask].mean() - pooled[~mask].mean())
    return obs, float(np.mean(np.abs(diffs) >= abs(obs) - tol)), len(diffs)


def welch(a, b, level: float = LEVEL) -> dict[str, float]:
    """mean(a) - mean(b), its Welch t interval and the Welch-Satterthwaite df. The df is never
    written: with the interval it would give both groups' standard deviations."""
    va, vb = np.var(a, ddof=1) / len(a), np.var(b, ddof=1) / len(b)
    df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1))
    half = stats.t.ppf((1 + level) / 2, df) * np.sqrt(va + vb)
    d = float(np.mean(a) - np.mean(b))
    return {"diff": d, "low": d - half, "high": d + half, "df": float(df)}


def t_interval(x, level: float = LEVEL) -> dict[str, float]:
    """mean(x) and its one-sample t interval (df = n - 1)."""
    x = np.asarray(x, float)
    half = stats.t.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {"mean": float(x.mean()), "low": x.mean() - half, "high": x.mean() + half, "n": len(x)}


def windows(model: pd.Series, voo: pd.Series, h: int, loss: float, trail: float) -> pd.DataFrame:
    """Every h-session window of two equity curves on the same sessions, each valued at the
    next session's open (a backtest's daily.csv): pct_change(h) at row t spans sessions
    t-h+1..t, open to open. One row for all the overlapping windows, then one per set of
    non-overlapping ones (offset o: the windows ending at rows h + o, 2h + o, ...): n, the first
    window's sessions, k_loss = windows whose model return <= ``loss``, k_trail = windows whose
    model minus VOO return <= ``trail``, and their shares."""
    if not model.index.equals(voo.index):
        raise ValueError("the two curves cover different sessions")
    r_m, r_v = model.pct_change(h).iloc[h:], voo.pct_change(h).iloc[h:]
    sessions = list(model.index)
    sets = {"overlapping": slice(None)}
    sets |= {f"non-overlapping, offset {o}": slice(o, None, h) for o in range(h)}
    rows = []
    for name, s in sets.items():
        m, x = r_m.iloc[s], (r_m - r_v).iloc[s]
        end = sessions.index(m.index[0])
        k_loss, k_trail = int((m <= loss).sum()), int((x <= trail).sum())
        rows.append(
            {
                "windows": name,
                "n": len(m),
                "first_window": f"{sessions[end - h + 1]}..{sessions[end]}",
                "k_loss": k_loss,
                "share_loss": k_loss / len(m),
                "k_trail": k_trail,
                "share_trail": k_trail / len(m),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- inputs


def read_t4() -> pd.DataFrame:
    """The per-participant T4 (both protocols), its yes/no columns as booleans."""
    t4 = pd.read_csv(OUT / "pilot_private" / "P0-3_T4_follow_and_timing.csv")
    for c in ("replied", "replied_before_0925", "on_time_override"):
        if t4[c].dtype != bool:  # a blank (pending) value would make it object
            raise SystemExit(f"P0-3's T4 column {c} is not all yes/no: a session pending?")
    return t4


def read_group_table() -> pd.DataFrame:
    gt = saved_table("R4_T4_group.csv")
    counts = ["n", "replies_recorded", "replied_by_0925", "pending"]
    return gt.astype(dict.fromkeys(counts, "Int64"))


def p03_run() -> dict[str, str]:
    """p0_3_pilot.py's run behind the group outputs, as R4.md records it."""
    text = (OUT / "sections" / "R4.md").read_text()
    stamp, cmd, neg = STAMP_RE.search(text), REPRO_RE.search(text), NEG_RE.search(text)
    if not (stamp and cmd and neg):
        raise SystemExit("sections/R4.md lacks its stamp, command or decision-time check")
    return {
        "commit": stamp[1],
        "runtime": stamp[2],
        "as_of": stamp[3],
        "command": cmd[1],
        "negative": neg[1],
        "text": text,
    }


def returns(root: Path, last: str) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """({group: its participants' 6-day returns after costs, as applied}, {follow-all, VOO}):
    account value at the last close / $20,000 - 1, from the ledger's state file."""
    roster = pd.read_csv(
        root / "pilot" / "roster.csv", usecols=["participant_id", "group"], dtype=str
    )
    st = read_state(root / "pilot" / "state" / f"{last}.json")
    ret = {p: st[p]["equity"] / CAPITAL - 1 for p in roster["participant_id"]}
    by = {
        g: np.array([ret[p] for p in roster.loc[roster["group"] == g, "participant_id"]])
        for g in GROUPS
    }
    return by, {
        FOLLOW_ALL: st["ENGINE"]["equity"] / CAPITAL - 1,
        VOO: st["VOO"]["equity"] / CAPITAL - 1,
    }


def equity(run: str) -> pd.Series:
    """The run's saved daily equity, its sessions as text (as P1-2c_test_daily.csv's)."""
    return pd.read_csv(saved_backtest(run, "daily.csv"), index_col="session")["equity"]


# ---------------------------------------------------------------- checks


def check_operator_summary(root: Path, gt: pd.DataFrame, last: str) -> str:
    """T4-group's group means and benchmarks at the last close against the operator's own
    summary (pilot/summary_accounts.csv: id, group, final_equity; group means only)."""
    f = root / "pilot" / "summary_accounts.csv"
    if not f.exists():
        return "The operator's summary (pilot/summary_accounts.csv) is absent: not compared."
    s = pd.read_csv(f, usecols=["id", "group", "final_equity"], dtype={"id": str})
    theirs = s[s["group"].isin(GROUPS)].groupby("group")["final_equity"].mean()
    theirs = {GROUP_ROW[g]: v for g, v in theirs.items()}
    theirs |= {FOLLOW_ALL: s.loc[s["id"] == "ENGINE", "final_equity"].iloc[0]}
    theirs |= {VOO: s.loc[s["id"] == "VOO", "final_equity"].iloc[0]}
    end = gt[gt["date"] == last].set_index("row")["account_value"]
    bad = [r for r, v in theirs.items() if abs(v - end[r]) > 0.005]
    if bad:
        raise SystemExit(f"T4-group differs from the operator's summary at the last close: {bad}")
    return (
        "T4-group's two group means and both benchmarks at the Day 6 close equal the operator's "
        "own summary (pilot/summary_accounts.csv) to the cent."
    )


def check_against_r10(by: dict, bench: dict, gt: pd.DataFrame, last: str) -> str:
    """The group means and benchmarks equal T4-group's account values at the last close."""
    end = gt[gt["date"] == last].set_index("row")["account_value"]
    got = {REC: by[GROUPS[0]].mean(), CTL: by[GROUPS[1]].mean()} | bench
    bad = [r for r, v in got.items() if abs((1 + v) * CAPITAL - end[r]) > 0.005]
    if bad:
        raise SystemExit(f"returns differ from R10's T4-group at the last close: {bad}")
    return (
        "The group means and both benchmarks, as returns x $20,000, equal T4-group's (R10's) "
        "account values at the Day 6 close to the cent."
    )


def p12c_equal(model: pd.Series, voo: pd.Series) -> str:
    """Stops unless the two curves equal P1-2c's test paths (sessions and every value)."""
    p = saved_table("P1-2c_test_daily.csv")
    p = p[p["model"] == P12C[0]]
    for name, path, ours in (("model", P12C[1], model), ("VOO", P12C[2], voo)):
        theirs = p.loc[p["path"] == path].set_index("session")["equity"]
        if not theirs.index.equals(ours.index) or not (theirs == ours).all():
            raise SystemExit(f"the frozen {name} curve differs from P1-2c's '{path}'")
    return (
        f"Both curves equal P1-2c_test_daily.csv's ({P12C[0]}: '{P12C[1]}' and '{P12C[2]}'): "
        f"the same {len(model):,} sessions, every value bit for bit."
    )


# ---------------------------------------------------------------- R10


def replies(gt: pd.DataFrame, t4: pd.DataFrame) -> pd.DataFrame:
    """Per session and group: replied by 09:25 as applied (T4-group's: the team's on-time
    ruling counted), of which by that ruling, and by arrival time alone (the original
    protocol). Stops unless T4-group's count = arrived by 09:25 + ruled on time."""
    a = t4[t4["protocol"] == AS_APPLIED]
    o = t4[t4["protocol"] == ORIGINAL]
    rows = []
    for r in gt[gt["row"].isin([REC, CTL])].sort_values(["date", "row"]).itertuples():
        g = next(k for k, v in GROUP_ROW.items() if v == r.row)
        x = a[(a["date"] == r.date) & (a["group"] == g)]
        y = o[(o["date"] == r.date) & (o["group"] == g)]
        ruled = int((x["on_time_override"] & ~x["replied_before_0925"]).sum())
        if int(r.replied_by_0925) != int(x["replied_before_0925"].sum()) + ruled:
            raise SystemExit(f"Day {r.day} {r.row}: T4-group's replies by 09:25 do not add up")
        rows.append(
            {
                "date": r.date,
                "day": r.day,
                "group": g,
                "n": int(r.n),
                "replied": int(r.replies_recorded),
                "as_applied": int(r.replied_by_0925),
                "by_ruling": ruled,
                "original": int(y["replied_before_0925"].sum()),
            }
        )
    return pd.DataFrame(rows)


def replies_table(rp: pd.DataFrame) -> pd.DataFrame:
    """Replies by 09:25 per session and over the pilot, by group and in all."""

    def row(label: str, x: pd.DataFrame) -> dict:
        s = {g: x[x["group"] == g][["as_applied", "n"]].sum() for g in GROUPS}
        n, tot, orig = int(x["n"].sum()), int(x["as_applied"].sum()), int(x["original"].sum())
        return {
            "session": label,
            "recommendation group": f"{s[GROUPS[0]]['as_applied']}/{s[GROUPS[0]]['n']}",
            "control group": f"{s[GROUPS[1]]['as_applied']}/{s[GROUPS[1]]['n']}",
            "all, as applied": f"{tot}/{n} ({tot / n:.0%})",
            "of which by the team's ruling": int(x["by_ruling"].sum()) or "",
            "by arrival time (original protocol)": f"{orig}/{n} ({orig / n:.0%})",
            "replies recorded": f"{int(x['replied'].sum())}/{n}",
        }

    out = [row(f"Day {day} ({day_label(d)})", x) for (d, day), x in rp.groupby(["date", "day"])]
    return pd.DataFrame([*out, row(f"All {rp['date'].nunique()} sessions", rp)])


def follow_means(t4: pd.DataFrame, gt: pd.DataFrame) -> pd.DataFrame:
    """Each group's mean F and D, as applied, over all its participant-sessions and over those
    with a reply. Stops unless the mean over all of them equals the mean of T4-group's daily
    group means (to T4-group's rounding)."""
    a = t4[(t4["protocol"] == AS_APPLIED) & (t4["returns_status"] == "done")]
    rows = []
    for g in GROUPS:
        x = a[a["group"] == g]
        for basis, y in ((ALL, x), (REPLIED, x[x["replied"]])):
            rows.append({"group": g, "participant-sessions": basis, "n": len(y)})
            rows[-1] |= {"F": y["F"].mean(), "D": y["D"].mean()}
        daily = gt.loc[gt["row"] == GROUP_ROW[g], ["F", "D"]].mean()
        if (daily - x[["F", "D"]].mean()).abs().max() > 1e-4:
            raise SystemExit(f"{g}: the mean F or D over the sessions != the daily means' mean")
    return pd.DataFrame(rows)


def follow_rates(fm: pd.DataFrame) -> pd.DataFrame:
    """R10's mean follow rates for R6 (``follow_means``), group level only: the recommendation
    group's mean F and D over all its participant-sessions and over those with a reply, and the
    control group's mean F over all, each with its count of participant-sessions."""
    x = fm.set_index(["group", "participant-sessions"])
    keep = {(GROUPS[0], ALL): "FD", (GROUPS[0], REPLIED): "FD", (GROUPS[1], ALL): "F"}
    rows = []
    for (g, basis), rates in keep.items():
        rows.append((g, basis, "n", int(x.loc[(g, basis), "n"])))
        rows += [(g, basis, f"mean_{c}", float(x.loc[(g, basis), c])) for c in rates]
    return pd.DataFrame(
        rows, columns=["group", "participant_sessions", "quantity", "value"], dtype=object
    )


def f4_table() -> pd.DataFrame:
    f4 = saved_table("F4_pilot_accounts.csv")
    out = f4.pivot_table(index=["x", "label"], columns="line", values="account_value", sort=False)
    out = out[[REC, CTL, FOLLOW_ALL, VOO]].map(lambda v: f"${v:,.2f}")
    return out.reset_index(level="label").rename(columns={"label": "point"})


def ruled_replies(t4: pd.DataFrame) -> list[dict]:
    """The replies the team ruled on time that did not arrive by 09:25: day, group, when."""
    a = t4[(t4["protocol"] == AS_APPLIED) & t4["on_time_override"] & ~t4["replied_before_0925"]]
    return [
        {
            "day": r.day,
            "group": r.group,
            "when": "after the 09:30 open" if r.minutes_left_before_open < 0 else "after 09:25",
        }
        for r in a.itertuples()
    ]


def repeated_negatives(t4: pd.DataFrame) -> tuple[int, int]:
    """(negative decision times, how many of them carry the same reply time as the same
    participant's reply to the previous session), counts only."""
    a = t4[t4["protocol"] == AS_APPLIED].dropna(subset=["minutes_left_before_open"])
    at = pd.to_datetime(a["date"] + f" {OPEN}") - pd.to_timedelta(
        a["minutes_left_before_open"].round(), unit="min"
    )
    reply = dict(zip(zip(a["date"], a["participant_id"], strict=True), at, strict=True))
    dates = sorted(set(t4["date"]))
    neg = a[a["decision_minutes"] < 0]
    same = sum(
        reply.get((dates[dates.index(r.date) - 1], r.participant_id))
        == reply[(r.date, r.participant_id)]
        for r in neg.itertuples()
        if dates.index(r.date) > 0
    )
    return len(neg), int(same)


def r10_text(gt, t4, rp, fm, run, summary, stamp, last) -> str:
    end = gt[gt["date"] == last].set_index("row")
    done = sorted(set(zip(gt["day"], gt["date"], strict=True)))
    covered, k = span(done), len(done)
    rec = fm[fm["group"] == GROUPS[0]].set_index("participant-sessions")
    ctl = fm[fm["group"] == GROUPS[1]].set_index("participant-sessions")
    tot, n = int(rp["as_applied"].sum()), int(rp["n"].sum())

    def acct(row: str) -> str:
        v = end.at[row, "account_value"]
        return f"${v:,.2f} ({(v / CAPITAL - 1) * 100:+.2f}%)"

    answer = (
        f"Over {covered}, as applied, the recommendation group held on average "
        f"{rec.at[ALL, 'F']:.1%} of the recommended portfolio by size and "
        f"{rec.at[ALL, 'D']:.1%} of the recommended names on the recommended side "
        f"({rec.at[ALL, 'n']} participant-sessions; {rec.at[REPLIED, 'F']:.1%} and "
        f"{rec.at[REPLIED, 'D']:.1%} over the {rec.at[REPLIED, 'n']} with a reply), "
        f"the control group {ctl.at[ALL, 'F']:.1%} by size, and {tot} of {n} replies came by "
        f"09:25. At the Day {done[-1][0]} close the mean account value was {acct(REC)} for the "
        f"recommendation group and {acct(CTL)} for the control group, against {acct(FOLLOW_ALL)} "
        f"for following every recommendation and {acct(VOO)} for VOO."
    )
    table = md_table(fmt_group(gt))
    if table not in run["text"]:
        raise SystemExit("R10's T4-group table differs from R4.md's")
    ruled = ruled_replies(t4)
    note = " ".join([GROUP_TABLE_NOTE, *ruled_notes(ruled)])
    follow = fm.assign(
        F=fm["F"].map(lambda v: f"{v:.1%}"), D=fm["D"].map(lambda v: f"{v:.1%}")
    ).rename(columns={"F": "mean F (by size)", "D": "mean D (direction)"})
    d1 = rp[rp["day"] == 1].set_index("group")
    r1, c1 = d1.loc[GROUPS[0]], d1.loc[GROUPS[1]]

    def day1(g: str) -> str:
        x, when = d1.loc[g], {r["when"] for r in ruled if r["day"] == 1 and r["group"] == g}
        k = x["by_ruling"]
        ruling = (
            f" (including {k} repl{'y' if k == 1 else 'ies'} the team ruled on time, which "
            f"arrived {' or '.join(sorted(when))})"
            if k
            else ""
        )
        return f"{x['as_applied']} of {x['n']}{ruling}"

    r11_0 = (
        f"Yes: the {r1['as_applied'] + c1['as_applied']} of {r1['n'] + c1['n']} on Day 1 is "
        f"already the as-applied count (T4-group is as applied): the recommendation group "
        f"{day1(GROUPS[0])} and the control group {day1(GROUPS[1])}. By arrival time alone "
        "(the original protocol) it is "
        f"{r1['original'] + c1['original']} of {r1['n'] + c1['n']}: {r1['original']} of "
        f"{r1['n']} in the recommendation group and {c1['original']} of {c1['n']} in the control "
        "group."
    )
    neg, same = repeated_negatives(t4)
    which = "The negative time" if neg == 1 else f"{same} of the {neg} negative times"
    repeat = (
        f" {which} equals the same participant's reply time for the previous session: most "
        "likely one message entered for both sessions."
        if same
        else ""
    )
    return f"""# R10: the field pilot's final analysis by group: {covered}

Group means only, as applied (the team's ruling); participant-level outputs stay in the
git-ignored results/final/pilot_private/.

**Answer.** {answer}

## T4-group (final, {k} sessions)

{table}

{note}

CSV: `results/final/tables/R4_T4_group.csv` (the same table as R4.md's).

## F4: group-mean account value at each close

`results/final/figures/F4_pilot_accounts.png`: the two groups' means, follow-all and VOO, no
participant line; subtitle "... {k} trading days, pilot complete". Its data,
`results/final/tables/F4_pilot_accounts.csv`:

{md_table(f4_table())}

## Replies by 09:25, per session

{md_table(replies_table(rp))}

As applied = T4-group's count: the replies that came at or before 09:25 plus the replies the
team ruled on time (pilot/on_time_overrides.csv). By arrival time = the replies that came at or
before 09:25 (what the original protocol counts). Replies recorded = participants with decision
rows for the session, at any time.

## The pilot's mean follow rate (for R6)

As applied: each participant-session's F (share of the recommended portfolio's size held) and D
(share of the recommended names held on the recommended side) after the open's trades, averaged
over the group's participant-sessions of the {k} sessions (group aggregates only):

{md_table(follow[["group", "participant-sessions", "n", "mean F (by size)", "mean D (direction)"]])}

Over all participant-sessions the mean equals the mean of the {k} daily group means in T4-group
(checked to 0.01 pp). A participant-session without a reply keeps the previous positions,
measured against that session's recommendation (not set to zero). The control group gets no
recommendation; its rates measure contamination.

### R11-0 question

{r11_0}

## Decision times (send times)

{run["negative"]}{repeat}

## Command, commit, runtime

p0_3_pilot.py, the final rerun over the {k} sessions (writes T4-group, F4, P0-3.md, R4.md and
pilot_private/): commit {run["commit"]}, runtime {run["runtime"]} s, as of {run["as_of"]}.

```bash
{run["command"]}
```

This section, R11-3.md, tables/R11-3_pilot_tests.csv and tables/{FOLLOW_RATES}: {stamp}

```bash
{" ".join(["python scripts/final/r11_3_pilot_tests.py", *sys.argv[1:]])}
```

## Deviations and assumptions

- Send times (the team's ruling): pilot/email_sent_at.csv (a team member's inbox, to the
  second) where its row does not conflict with the operator's pilot/sent_times.csv (to the
  minute; a conflict = more than a minute apart), else sent_times.csv. "Decision times" above
  gives each session's source and the conflict. Decision times appear only in pilot_private/
  and in that count; no group-level number depends on them. The change (with F4's "pilot
  complete" subtitle) was checked when made: T4-group's and F4's CSVs came out byte-identical
  to the run at 0d527a8. {summary}
- As applied (the team's ruling): the ledger's accounts, the late Day-1 reply the team applied
  at the open included and counted as replied by 09:25 (pilot/on_time_overrides.csv).
- The rerun command R4.md prints for a next session points at the worktree that ran it; the
  pilot is over, so none is due.
- {SCAN}
"""


# ---------------------------------------------------------------- R11-3


def pp(x: float) -> str:
    return f"{x * 100:+.2f} pp"


def pc(x: float) -> str:
    return f"{x * 100:+.2f}%"


def share(k: int, n: int) -> str:
    return f"{k} / {n:,} ({k / n:.1%})"


def r11_3_text(by, bench, perm, wl, daily, bt, ref, checks, stamp, last) -> str:
    n_rec, n_ctl = len(by[GROUPS[0]]), len(by[GROUPS[1]])
    m_rec, m_ctl = by[GROUPS[0]].mean(), by[GROUPS[1]].mean()
    obs, p, splits = perm
    fa, vo = bench[FOLLOW_ALL], bench[VOO]
    ov = bt.iloc[0]
    no = bt.iloc[1:]
    apart = p <= 0.05 or not wl["low"] <= 0 <= wl["high"]
    q_lo, q_hi = ref["q_trail"]
    inside = q_lo <= fa - vo <= q_hi
    daily_apart = not daily["low"] <= 0 <= daily["high"]
    answer = (
        f"With {n_rec} + {n_ctl} participants over {H} sessions, the recommendation group's mean "
        f"6-day return after costs (as applied) was {pc(m_rec)} against {pc(m_ctl)} for the "
        f"control group, a difference of {pp(obs)} (exact permutation p = {p:.2f} over the "
        f"{splits} splits, the smallest possible being {2 / splits:.2f}; Welch 95% interval "
        f"{pp(wl['low'])} to {pp(wl['high'])}), so the two groups "
        f"{'can' if apart else 'cannot'} be told apart. Following every recommendation returned "
        f"{pc(fa)} against {pc(vo)} for VOO ({pp(fa - vo)}, one account pair), a shortfall that "
        f"{ov['share_trail']:.1%} of the {ov['n']:,} overlapping 6-session windows of the Linear "
        f"(developed) backtest reach ({ov['share_loss']:.1%} lose {abs(fa):.2%} or more): in "
        f"the backtest's lower tail but {'inside' if inside else 'outside'} its central 95% "
        f"({pp(q_lo)} to {pp(q_hi)})."
    )
    groups = pd.DataFrame(
        [
            ("effective n", f"{n_rec} + {n_ctl} participants, {H} sessions"),
            ("recommendation group, mean 6-day return", pc(m_rec)),
            ("control group, mean 6-day return", pc(m_ctl)),
            ("difference (recommendation - control)", pp(obs)),
            (
                "exact permutation test, two-sided p",
                f"{p:.2f} ({round(p * splits)} of {splits} splits; smallest possible "
                f"{2 / splits:.2f})",
            ),
            (
                "Welch t 95% interval of the difference (reference)",
                f"{pp(wl['low'])} to {pp(wl['high'])}",
            ),
            ("told apart from zero", "yes" if apart else "no"),
        ],
        columns=["quantity", "value"],
    )
    bench_t = pd.DataFrame(
        [
            ("effective n", f"one account pair, {H} sessions"),
            ("follow-all, 6-day return", pc(fa)),
            ("VOO, 6-day return", pc(vo)),
            ("follow-all - VOO", pp(fa - vo)),
            ("backtest: 6-session windows losing as much or more", share(ov["k_loss"], ov["n"])),
            (
                "backtest: 6-session windows trailing VOO as much or more",
                share(ov["k_trail"], ov["n"]),
            ),
            ("backtest: central 95% of 6-session model - VOO", f"{pp(q_lo)} to {pp(q_hi)}"),
            (
                "pilot: mean daily follow-all - VOO, t 95% interval (reference)",
                f"{pp(daily['mean'])} ({pp(daily['low'])} to {pp(daily['high'])}) per session; "
                f"n = {daily['n']} sessions, follow-all behind VOO on {daily['behind']}",
            ),
            (
                "told apart from zero",
                f"from the pilot's {daily['n']} daily differences "
                f"{'yes' if daily_apart else 'no'} (the t interval "
                f"{'excludes' if daily_apart else 'includes'} zero, sessions taken as "
                f"independent); against the backtest the 6-day shortfall is "
                f"{'inside' if inside else 'outside'} the central 95% of its 6-session windows",
            ),
        ],
        columns=["quantity", "value"],
    )
    nwin = no.assign(
        loss=[share(k, n) for k, n in zip(no["k_loss"], no["n"], strict=True)],
        trail=[share(k, n) for k, n in zip(no["k_trail"], no["n"], strict=True)],
    )[["windows", "first_window", "loss", "trail"]].rename(
        columns={
            "first_window": "first window (sessions)",
            "loss": f"model <= {pc(fa)}",
            "trail": f"model - VOO <= {pp(fa - vo)}",
        }
    )
    fa_end, vo_end = (1 + fa) * CAPITAL, (1 + vo) * CAPITAL
    half = ", a half session" if session_close(ref["day1"]).hour < 16 else ""
    return f"""# R11-3: the pilot, recommendation group vs control group

Group level only: no participant's number, rank or label (the per-participant returns stay in
memory). Effective n: {n_rec} + {n_ctl} participants, {H} sessions: {ref["span"]}.

**Answer.** {answer}

## Recommendation group vs control group

Outcome: each participant's 6-day return after costs, as applied = account value at the Day 6
close (pilot/state/{last}.json, the ledger's) / $20,000 - 1.

{md_table(groups)}

The permutation test pools the six returns and takes every one of the C(6,3) = {splits} ways to
split them into 3 and 3: p = the share of splits whose |difference of group means| is at least
the observed one (ties within {TIE_TOL:g}). Each split's mirror (the groups swapped) has the
same |difference|, so p moves in steps of {2 / splits:.2f} and cannot be below {2 / splits:.2f}:
with 3 + 3 no outcome could reach p < 0.05. The Welch interval (unequal variances,
Welch-Satterthwaite df) is for reference only: with 3 per group its normality assumption cannot
be checked. "Told apart from zero" = p <= 0.05 or a Welch interval without zero. {checks[0]}

## Follow-all minus VOO over the same {H} sessions, with its backtest reference

{md_table(bench_t)}

How the backtest reference is computed (the team lead's recipe, recomputed from the frozen
runs): the equity curves of `runs/report/{MODEL_RUN}/backtest/daily.csv` (Linear (developed),
long-short, $20,000, after costs) and `runs/report/{VOO_RUN}/backtest/daily.csv` (buy-and-hold
VOO) over the test path's {ref["sessions"]:,} sessions {ref["first"]}..{ref["last"]};
r6 = equity.pct_change(6), {ov["n"]:,} overlapping windows. A window "loses this much" when
r6_model <= the follow-all account's {pc(fa)} ({fa_end:,.2f} / 20,000 - 1) and "trails VOO this
much" when r6_model - r6_VOO <= {pp(fa - vo)} (follow-all {fa_end:,.2f} vs VOO {vo_end:,.2f}).
The thresholds are the exact pilot returns; rounded to {fa * 100:.2f}% and
{(fa - vo) * 100:.2f} pp they give the same counts. {checks[1]} The central 95% is the 2.5th to
97.5th percentile over the {ov["n"]:,} windows.

Non-overlapping windows (sensitivity): consecutive {H}-session blocks from the first window
(offset 0: {no.iloc[0]["n"]} windows, the first over the sessions {no.iloc[0]["first_window"]}),
and from each of the next five starting sessions:

{md_table(nwin)}

Over the six offsets the share losing as much ranges {no["share_loss"].min():.1%} to
{no["share_loss"].max():.1%}, the share trailing VOO as much {no["share_trail"].min():.1%} to
{no["share_trail"].max():.1%}.

Caveats:
- Overlapping windows share up to 5 of their 6 sessions, so the {ov["n"]:,} are far from
  independent (about {ov["n"] // H} non-overlapping ones); the shares are frequencies on one
  test path, not probabilities with an interval.
- Timing: the pilot starts from cash at the Day-1 open ({day_label(ref["day1"])}{half}) and is
  valued at the Day-6 close, close to close in between; the backtest's daily equity is valued
  at each next open, so its windows run open to open over {H} sessions, with the positions held
  at their start. The pilot's span lacks the last overnight move (Day-6 close to the next open).
- Model: the pilot traded the frozen Linear (developed) configuration (v29):
  scripts/field_eval/recommend.py trains `runs/report/v29/run.json`'s config unchanged for the
  fold of each session's month (Nov and Dec 2026, fitted as the backtest fits each month) and
  sizes the book with the backtest's trader and share sizing for a fresh $20,000 at the
  previous close. The backtest's test path ends {ref["last"]}; the pilot's two folds are not
  in it.
- Sizing: the pilot's follow-all account holds the $20,000-sized book every session, so as it
  lost its gross exposure at the open went above its account value (P0-3.md lists the
  sessions); the backtest sizes to its current equity under a gross cap of 1.
- Costs: the same model (4 bp quoted spread, exits pay half; $0.0035 per share, $0.35 minimum;
  1% a year borrow on shorts). The pilot's VOO is a fractional $20,000 bought at the Day-1 open
  without costs; the backtest's VOO pays the cost model.
- The daily t interval treats the {H} sessions' follow-all minus VOO returns as independent
  draws around one mean; one market week says little about that mean, and the backtest windows
  are the better reference.

## Command, commit, runtime

{stamp}

```bash
{" ".join(["python scripts/final/r11_3_pilot_tests.py", *sys.argv[1:]])}
```

Run after p0_3_pilot.py (R10.md gives its command); also writes R10.md. CSV:
`results/final/tables/R11-3_pilot_tests.csv` (the numbers above, unrounded).

## Deviations and assumptions

- Outcome as applied (the ledger's accounts, the team's ruling): the late Day-1 reply the team
  applied at the open counts as applied. No original-protocol version is tested.
- Only group-level quantities are reported, as ruled: no per-group standard deviation, range or
  median. The Welch interval is the one exception the handoff requires; the df is not shown,
  since with the interval it would give both groups' standard deviations.
- {SCAN}
"""


def csv_rows(by, bench, perm, wl, daily, bt, ref) -> pd.DataFrame:
    obs, p, splits = perm
    fa, vo = bench[FOLLOW_ALL], bench[VOO]
    rows = [
        ("groups", "participants_recommendation", len(by[GROUPS[0]]), "count"),
        ("groups", "participants_control", len(by[GROUPS[1]]), "count"),
        ("groups", "sessions", H, "count"),
        ("groups", "mean_return_recommendation", by[GROUPS[0]].mean(), "fraction"),
        ("groups", "mean_return_control", by[GROUPS[1]].mean(), "fraction"),
        ("groups", "difference_recommendation_minus_control", obs, "fraction"),
        ("permutation", "splits", splits, "count"),
        ("permutation", "p_two_sided", p, "share of splits"),
        ("permutation", "smallest_possible_p", 2 / splits, "share of splits"),
        ("welch", "ci95_low", wl["low"], "fraction"),
        ("welch", "ci95_high", wl["high"], "fraction"),
        ("follow_all_vs_voo", "follow_all_return", fa, "fraction"),
        ("follow_all_vs_voo", "voo_return", vo, "fraction"),
        ("follow_all_vs_voo", "difference", fa - vo, "fraction"),
        ("follow_all_vs_voo", "daily_difference_mean", daily["mean"], "per session"),
        ("follow_all_vs_voo", "daily_difference_ci95_low", daily["low"], "per session"),
        ("follow_all_vs_voo", "daily_difference_ci95_high", daily["high"], "per session"),
        ("backtest", "sessions", ref["sessions"], f"{ref['first']}..{ref['last']}"),
        ("backtest", "model_minus_voo_q2.5", ref["q_trail"][0], "fraction"),
        ("backtest", "model_minus_voo_q97.5", ref["q_trail"][1], "fraction"),
    ]
    for r in bt.itertuples():
        part = "backtest_" + r.windows.replace("non-overlapping, offset ", "nonoverlapping_")
        rows += [
            (part, "windows", r.n, f"first {r.first_window}"),
            (part, "k_loss", r.k_loss, "model 6-session return <= follow-all's"),
            (part, "share_loss", r.share_loss, "fraction of windows"),
            (part, "k_trail", r.k_trail, "model - VOO <= follow-all - VOO"),
            (part, "share_trail", r.share_trail, "fraction of windows"),
        ]
    return pd.DataFrame(rows, columns=["part", "quantity", "value", "note"], dtype=object)


# ---------------------------------------------------------------- main


def main() -> None:
    t0 = time.time()
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pilot-root", type=Path, default=DEFAULT_ROOT)
    args = ap.parse_args()

    gt, t4, run = read_group_table(), read_t4(), p03_run()
    last = gt["date"].max()
    if last != LAST_DAY or (gt["results"] != "in").any():
        raise SystemExit(f"T4-group ends at {last} or has pending results: not the whole pilot")
    rp, fm = replies(gt, t4), follow_means(t4, gt)

    summary = check_operator_summary(args.pilot_root, gt, last)
    by, bench = returns(args.pilot_root, last)
    checks = [check_against_r10(by, bench, gt, last)]
    perm = permutation_p(by[GROUPS[0]], by[GROUPS[1]])
    wl = welch(by[GROUPS[0]], by[GROUPS[1]])
    sp = stats.ttest_ind(by[GROUPS[0]], by[GROUPS[1]], equal_var=False)
    ci = sp.confidence_interval(LEVEL)
    if not np.allclose([wl["low"], wl["high"], wl["df"]], [ci.low, ci.high, sp.df], rtol=1e-9):
        raise SystemExit("the Welch interval differs from scipy's")

    acc = gt[gt["row"].isin([FOLLOW_ALL, VOO])].pivot(
        index="date", columns="row", values="account_value"
    )
    start = pd.DataFrame({FOLLOW_ALL: [CAPITAL], VOO: [CAPITAL]})
    r_day = pd.concat([start, acc]).pct_change().iloc[1:]
    d_day = r_day[FOLLOW_ALL] - r_day[VOO]
    daily = t_interval(d_day) | {"behind": f"{int((d_day < 0).sum())} of {len(d_day)}"}

    model, voo = equity(MODEL_RUN), equity(VOO_RUN)
    checks.append(p12c_equal(model, voo))
    fa, vo = bench[FOLLOW_ALL], bench[VOO]
    bt = windows(model, voo, H, fa, fa - vo)
    rounded = windows(model, voo, H, round(fa, 4), round(fa - vo, 4)).iloc[0]
    if (rounded["k_loss"], rounded["k_trail"]) != (bt.iloc[0]["k_loss"], bt.iloc[0]["k_trail"]):
        raise SystemExit("the rounded thresholds give other counts: reword R11-3.md")
    excess = (model.pct_change(H) - voo.pct_change(H)).iloc[H:]
    days = sorted(set(zip(gt["day"], gt["date"], strict=True)))
    ref = {
        "sessions": len(model),
        "first": model.index[0],
        "last": model.index[-1],
        "q_trail": tuple(np.quantile(excess, [(1 - LEVEL) / 2, (1 + LEVEL) / 2])),
        "day1": days[0][1],
        "span": span(days),
    }

    stamp = f"Commit {commit_of()}; runtime {RUNTIME} s."
    texts = {
        "sections/R10.md": r10_text(gt, t4, rp, fm, run, summary, stamp, last),
        "sections/R11-3.md": r11_3_text(by, bench, perm, wl, daily, bt, ref, checks, stamp, last),
        "tables/R11-3_pilot_tests.csv": csv_rows(by, bench, perm, wl, daily, bt, ref).to_csv(
            index=False
        ),
        f"tables/{FOLLOW_RATES}": follow_rates(fm).to_csv(index=False),
    }
    mine, others = privacy_scan(args.pilot_root / "pilot" / "roster.csv", texts)
    if leaked := {k: h for k, h in mine.items() if any(h.values())}:
        raise SystemExit(f"privacy scan hits (nothing written): {leaked}")
    line = "Privacy scan (p0_3_pilot's: roster first names and emails, participant ids; counts "
    line += "only): " + scan_text(mine, others)
    runtime = f"{time.time() - t0:.1f}"
    for k, text in texts.items():
        (out_dir() / k).write_text(text.replace(SCAN, line).replace(RUNTIME, runtime))

    print(texts["sections/R11-3.md"].split("## Recommendation")[0].strip() + "\n")
    print(md_table(replies_table(rp)) + "\n")
    print(md_table(fm.round(4)) + "\n")
    print(bt.to_string(index=False) + "\n")
    for c in [summary, *checks, line]:
        print("  check:", c)
    print(
        "wrote results/final/sections/R10.md, R11-3.md, tables/R11-3_pilot_tests.csv and "
        f"tables/{FOLLOW_RATES} ({runtime} s)"
    )


if __name__ == "__main__":
    main()
