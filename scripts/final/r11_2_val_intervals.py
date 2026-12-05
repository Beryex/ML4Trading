"""R11-2: intervals for the validation column of the report's main table.

    python scripts/final/r11_2_val_intervals.py        # a few seconds, one process

For every method of the main table (``common.MAIN_TABLE``), and Linear (developed) and Hybrid
(developed) as reference rows: the 80-fold mean validation net Sharpe with a 95% percentile
interval from P0-5's circular block bootstrap (``common.boot_ci``: blocks of ``BLOCK`` = 12
folds, ``DRAWS`` draws, seed ``SEED``), and the paired fold-by-fold difference from Buy-and-hold
VOO's validation net Sharpe with its interval and a two-sided bootstrap p (``p_two_sided``). Every
interval and p uses ``common.resample``'s fixed-seed draws, so the method, VOO and their
difference are resampled on the same folds. The iid intervals (folds drawn singly) are in the CSV
only. Plus the effective n: the folds' validation windows (fold.json ``val``) and how many
non-overlapping 12-month windows they span.

A fold's value:

- a run's (``runs/report/<run>``): fold.json ``candidate_val_net_sharpe[chosen]``
  (``common.recorded_val_scores``), the net Sharpe of the chosen candidate's validation book
  (``ml4trading.train``: traded from flat over the validation window minus its first
  ``embargo_days`` sessions; ``chosen`` is the first best candidate);
- the Vol switch's (no run of its own): P1-2's q67-month switch on Linear (developed),
  ``tables/P1-2_val_folds.csv``, column ``val_net_sharpe`` of its 80 rows with model "Linear
  (developed)" and config "q67 month";
- reference, the Vol switch's walk-forward choice (P1-2's causal choice on Linear (developed),
  the Vol switch's test path): at fold B, P1-2_val_folds' score of the configuration that
  ``tables/P1-2_causal_choice.csv`` deploys at B.

Nothing is re-traded or retrained, and nothing is chosen: only saved fold.json / choice.json files
and P1-2's, P1-2-controls' and P1-4's tables are read, so no trial is added.

Checks (exit 1 when one fails):

- every run has the same 80 folds, validation windows and embargo as buy-and-hold VOO;
- in every fold of every run ``chosen`` is the first maximum of ``candidate_val_net_sharpe``, and
  each run has the number of candidates ``CANDIDATES`` says;
- the Grid pick's fold score is the higher of Linear (grid)'s and LightGBM (grid)'s, the
  Linear-or-Hybrid pick's the higher of Linear and Hybrid (developed)'s, both as their choice.json
  records them; the Real-time pick's is P1-4's score (``P1-4_val_folds.csv``) of the configuration
  its choice.json deploys;
- P1-2's always-the-model rows for Linear (developed) equal v29's fold.json, and P1-2-controls'
  always-VOO rows equal buy-and-hold VOO's, fold by fold (the tables are aligned by fold);
- every validation mean quoted before (``QUOTED``) is reproduced at its quoted decimals;
- ``boot_ci`` on P1-2's (q67 month - always the model) and P1-2-controls' (always VOO - always
  the model) fold differences reproduces their tabled block intervals exactly (the same method).

Writes results/final/tables/R11-2_val_intervals.csv (one row per method) and
R11-2_val_folds.csv (one row per method and fold), and prints the section's tables.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from common import (
    BLOCK,
    GRID_PICK,
    HYBRID,
    LGBM_GRID,
    LIN3,
    LINEAR,
    LINEAR_GRID,
    MAIN_TABLE,
    METHODS,
    MOMENTUM,
    PICK,
    QQQ_LABEL,
    REAL_TIME,
    SWITCH_CONFIG,
    VAL_MODELS,
    VOL_SWITCH,
    VOO_LABEL,
    boot_ci,
    boot_means,
    fold_meta,
    folds_of,
    interval,
    load_run,
    md_table,
    out_dir,
    p_text,
    p_two_sided,
    recorded_val_scores,
    run_dir_of,
    saved_choice,
    saved_table,
)
from p1_2_controls import ALWAYS_VOO, causal_plan
from p1_2_vol_switch import BASELINE

#: The reference row of the Vol switch's walk-forward choice.
SWITCH_WALK = "Vol switch, walk-forward choice"
#: The Vol switch's model in P1-2's tables.
SWITCH_MODEL = LINEAR
#: The rows after the main table's, in this order.
REFERENCE = (LINEAR, HYBRID, SWITCH_WALK)

#: Candidates per fold of the runs that score their own (a per-fold grid, or one candidate).
CANDIDATES = {
    VOO_LABEL: 1,
    QQQ_LABEL: 1,
    MOMENTUM: 1,
    LINEAR_GRID: 9,
    LIN3: 9,
    LGBM_GRID: 4,
    LINEAR: 1,
    HYBRID: 1,
}
#: How each fold score is chosen on validation: (kind, note). Kind "per fold": a maximum or
#: choice over candidates in every fold, scored on that fold; "configuration": one configuration
#: kept, among several, for its mean over these same folds; "none": nothing chosen.
SELECTION = {
    VOL_SWITCH: (
        "configuration",
        "the best of P1-2's 6 switch configurations on this 80-fold mean (on Linear (developed))",
    ),
    VOO_LABEL: ("none", "one candidate, nothing chosen"),
    QQQ_LABEL: ("none", "one candidate, nothing chosen"),
    GRID_PICK: ("per fold", "the higher of Linear (grid)'s and LightGBM (grid)'s fold scores"),
    PICK: ("per fold", "the higher of Linear and Hybrid (developed)'s fold scores"),
    LINEAR_GRID: ("per fold", "the best of 9 grid points"),
    LIN3: ("per fold", "the best of 9 grid points"),
    MOMENTUM: ("none", "one candidate, nothing chosen"),
    LGBM_GRID: ("per fold", "the best of 4 grid points"),
    REAL_TIME: (
        "per fold",
        "the score of the configuration (of 52) with the best mean over folds F2020-01..B, "
        "fold B included",
    ),
    LINEAR: (
        "configuration",
        "the highest mean of the 51 development trials (P2-1), kept as the developed model",
    ),
    HYBRID: ("configuration", "a development trial kept as the developed Hybrid"),
    SWITCH_WALK: (
        "per fold",
        "the score of the configuration (of 7) with the best mean over folds F2020-01..B, "
        "fold B included",
    ),
}
#: Validation means quoted before: method -> (value as quoted, where).
QUOTED = {
    VOL_SWITCH: ("1.584", "P1-2"),
    VOO_LABEL: ("1.088", "P1-2-controls (always VOO)"),
    QQQ_LABEL: ("1.078", "the round-3 handoff"),
    LINEAR_GRID: ("0.786", "P1-4"),
    LGBM_GRID: ("0.250", "P1-4, P2-1"),
    LINEAR: ("0.8734", "P0-0, P0-5"),
    HYBRID: ("0.8385", "P0-0, P0-5"),
}
#: Method -> run directory, for every method with a run: the main table's, then the reference
#: models.
METHOD_RUNS = {m: r for m, r in MAIN_TABLE.items() if r} | VAL_MODELS
#: P1-4's names of the configurations the Real-time pick chose among.
P1_4_NAMES = {LINEAR_GRID: "linear grid", LGBM_GRID: "nonlinear grid"}


# ---------------------------------------------------------------- pure helpers


def spanned_windows(first_start: str, last_end: str, months: int = 12) -> tuple[int, int]:
    """(calendar months from the month of ``first_start`` to that of ``last_end``, both
    included; how many non-overlapping windows of ``months`` fit in them)."""
    n = (pd.Period(last_end, "M") - pd.Period(first_start, "M")).n + 1
    return n, n // months


def intervals(x, base=None) -> dict:
    """The 80-fold mean of ``x`` with its 95% intervals (circular blocks of ``BLOCK`` folds, and
    iid), and, given ``base`` (paired fold by fold), the mean difference ``x - base`` with its
    intervals, whether the block interval excludes zero, its two-sided p and the share of folds
    above ``base``."""
    x = np.asarray(x, dtype=float)
    lo, hi = boot_ci(x, BLOCK)
    iid_lo, iid_hi = boot_ci(x)
    row = {
        "n_folds": len(x),
        "val_mean": float(x.mean()),
        "val_ci_lo": lo,
        "val_ci_hi": hi,
        "val_iid_ci_lo": iid_lo,
        "val_iid_ci_hi": iid_hi,
    }
    if base is None:
        return row
    d = x - np.asarray(base, dtype=float)
    means = boot_means(d, BLOCK)
    dlo, dhi = interval(means)
    diid_lo, diid_hi = boot_ci(d)
    p = p_two_sided(means)
    return row | {
        "diff_vs_voo": float(d.mean()),
        "diff_ci_lo": dlo,
        "diff_ci_hi": dhi,
        "diff_excludes_zero": bool(dlo > 0 or dhi < 0),
        "p_two_sided": p,
        "p_display": p_text(p),
        "share_folds_above_voo": float((d > 0).mean()),
        "diff_iid_ci_lo": diid_lo,
        "diff_iid_ci_hi": diid_hi,
    }


def signed(x: float, digits: int = 3) -> str:
    return f"{x:+.{digits}f}".replace("-", "−")


def plain(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace("-", "−")


# ---------------------------------------------------------------- reading the fold scores


def p1_2_scores(folds: list[str]) -> tuple[pd.Series, pd.Series, pd.DataFrame]:
    """(the Vol switch's fold scores, its walk-forward choice's, P1-2's fold table of
    ``SWITCH_MODEL``)."""
    v = saved_table("P1-2_val_folds.csv")
    v = v[v["model"] == SWITCH_MODEL]
    wide = v.pivot(index="fold", columns="config", values="val_net_sharpe").loc[folds]
    plan = causal_plan(SWITCH_MODEL)
    walk = pd.Series({f: wide.at[f, plan[f]] for f in folds}, name="val_net_sharpe")
    return wide[SWITCH_CONFIG].rename("val_net_sharpe"), walk, wide


# ---------------------------------------------------------------- checks


def window_failures(folds: list[str]) -> tuple[list[str], list[tuple[str, str]]]:
    """(failures, the validation windows of ``folds`` as VOO's fold.json records them): every
    run must have VOO's folds, windows and embargo."""
    voo = METHODS[VOO_LABEL]
    windows = [tuple(fold_meta(voo, f)["val"]) for f in folds]
    embargo = load_run(voo)[1].folds.embargo_days
    bad = []
    for method, run in METHOD_RUNS.items():
        if folds_of(run) != folds:
            bad.append(f"{method}: folds differ from VOO's")
        elif [tuple(fold_meta(run, f)["val"]) for f in folds] != windows:
            bad.append(f"{method}: validation windows differ from VOO's")
        if load_run(run)[1].folds.embargo_days != embargo:
            bad.append(f"{method}: embargo differs from VOO's")
    return bad, windows


def choice_failures(folds: list[str]) -> list[str]:
    """``chosen`` is the first best candidate in every fold of every run, and each run of
    ``CANDIDATES`` has that many candidates in every fold."""
    bad = []
    for method, run in METHOD_RUNS.items():
        for f in folds:
            fj = fold_meta(run, f)
            cands = fj["candidate_val_net_sharpe"]
            if fj["chosen"] != int(np.argmax(cands)):
                bad.append(f"{method} {f}: chosen {fj['chosen']} is not the first best")
            if method in CANDIDATES and len(cands) != CANDIDATES[method]:
                bad.append(f"{method} {f}: {len(cands)} candidates, not {CANDIDATES[method]}")
    return bad


def pick_failures(scores: dict[str, pd.Series], folds: list[str]) -> list[str]:
    """The two picks score the higher of their families' fold scores (as their choice.json
    records them); the Real-time pick scores P1-4's score of the configuration it deploys."""
    bad = []
    for pick, (a, b) in {GRID_PICK: (LINEAR_GRID, LGBM_GRID), PICK: (LINEAR, HYBRID)}.items():
        if not scores[pick].equals(np.maximum(scores[a], scores[b])):
            bad.append(f"{pick}: a fold score is not the higher of {a}'s and {b}'s")
        recorded = pd.DataFrame(saved_choice(MAIN_TABLE[pick])).set_index("fold").loc[folds]
        family = recorded.filter(like="val_sharpe_").to_numpy()
        if not np.array_equal(family, np.column_stack([scores[a], scores[b]])):
            bad.append(f"{pick}: choice.json's family scores differ from {a}'s and {b}'s")
    p14 = saved_table("P1-4_val_folds.csv").set_index(["fold", "config"])
    choice = saved_choice(MAIN_TABLE[REAL_TIME])
    deployed = [p14.at[(c["fold"], c["chosen"]), "val_net_sharpe"] for c in choice]
    if [c["fold"] for c in choice] != folds or deployed != scores[REAL_TIME].tolist():
        bad.append(f"{REAL_TIME}: a fold score is not P1-4's of the configuration it deploys")
    for method, name in P1_4_NAMES.items():
        if p14.xs(name, level="config")["val_net_sharpe"].loc[folds].tolist() != list(
            scores[method]
        ):
            bad.append(f"{method}: fold scores differ from P1-4's {name!r}")
    return bad


def alignment_failures(scores: dict[str, pd.Series], wide: pd.DataFrame, folds) -> list[str]:
    """P1-2's always-the-model rows are v29's fold.json scores, and P1-2-controls' always-VOO
    rows are buy-and-hold VOO's, fold by fold."""
    bad = []
    if not wide[BASELINE].rename("val_net_sharpe").equals(scores[LINEAR]):
        bad.append("P1-2's always-the-model rows differ from Linear (developed)'s fold.json")
    c = saved_table("P1-2c_val_folds.csv")
    c = c[c["config"] == ALWAYS_VOO]
    for model, g in c.groupby("model"):
        if g.set_index("fold")["val_net_sharpe"].loc[folds].tolist() != list(scores[VOO_LABEL]):
            bad.append(f"P1-2-controls' always-VOO rows ({model}) differ from VOO's fold.json")
    return bad


def quoted_failures(scores: dict[str, pd.Series]) -> list[str]:
    bad = []
    for method, (quoted, where) in QUOTED.items():
        got = float(scores[method].mean())
        if f"{got:.{len(quoted.split('.')[1])}f}" != quoted:
            bad.append(f"{method}: validation mean {got:.6f} != {quoted} quoted in {where}")
    return bad


def method_failures(scores: dict[str, pd.Series], wide: pd.DataFrame) -> list[str]:
    """``boot_ci`` reproduces P1-2's and P1-2-controls' tabled block intervals exactly."""
    base = scores[LINEAR].to_numpy()
    p12 = saved_table("P1-2_val_summary.csv").set_index(["model", "config"])
    p12c = saved_table("P1-2c_val_summary.csv").set_index(["model", "config"])
    cases = [
        ("P1-2 q67 month", wide[SWITCH_CONFIG].to_numpy(), p12.loc[(LINEAR, SWITCH_CONFIG)]),
        ("P1-2-controls always VOO", scores[VOO_LABEL].to_numpy(), p12c.loc[(LINEAR, ALWAYS_VOO)]),
    ]
    bad = []
    for name, x, row in cases:
        got = boot_ci(x - base, BLOCK)
        if got != (row["diff_block_ci_lo"], row["diff_block_ci_hi"]):
            bad.append(f"{name}: block interval {got} != tabled")
    return bad


# ---------------------------------------------------------------- the section's tables


def effective_n(folds: list[str], windows: list[tuple[str, str]]) -> dict:
    voo = METHODS[VOO_LABEL]
    first = pd.read_parquet(run_dir_of(voo) / "folds" / folds[0] / "val" / "daily.parquet")
    months, n_windows = spanned_windows(windows[0][0], windows[-1][1])
    return {
        "n_folds": len(folds),
        "first_fold": folds[0],
        "first_val_window": f"{windows[0][0]}..{windows[0][1]}",
        "first_scored_session": str(first["session"].min().date()),
        "last_fold": folds[-1],
        "last_val_window": f"{windows[-1][0]}..{windows[-1][1]}",
        "months_spanned": months,
        "n_nonoverlapping_12m_windows": n_windows,
        "blocks_per_draw": -(-len(folds) // BLOCK),
    }


def walk_forward_lag(folds: list[str]) -> dict:
    """The Real-time pick's fold-B score beside the fold-B score of the configuration it
    deployed at B-1 (chosen without fold B's window), over folds 2..80."""
    p14 = saved_table("P1-4_val_folds.csv").set_index(["fold", "config"])
    choice = saved_choice(MAIN_TABLE[REAL_TIME])
    chosen = [c["chosen"] for c in choice]
    same = [p14.at[(f, c), "val_net_sharpe"] for f, c in zip(folds, chosen, strict=True)]
    lag = [p14.at[(f, c), "val_net_sharpe"] for f, c in zip(folds[1:], chosen[:-1], strict=True)]
    first_max = p14.xs(folds[0], level="fold")["val_net_sharpe"].max()
    return {
        "same_fold_mean_2_80": float(np.mean(same[1:])),
        "previous_choice_mean_2_80": float(np.mean(lag)),
        "first_fold_score": float(same[0]),
        "first_fold_max_of_52": float(first_max),
    }


def section_table(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in table.itertuples(index=False):
        is_voo = r.method == VOO_LABEL
        rows.append(
            {
                "method": r.method if r.role == "main" else f"{r.method} (reference)",
                "80-fold mean [95% CI]": (
                    f"{plain(r.val_mean)} [{plain(r.val_ci_lo)}, {plain(r.val_ci_hi)}]"
                ),
                "selection-biased?": "no" if r.selection == "none" else f"yes ({r.selection})",
                "minus VOO [95% CI]": "—"
                if is_voo
                else f"{signed(r.diff_vs_voo)} [{signed(r.diff_ci_lo)}, {signed(r.diff_ci_hi)}]",
                "excludes 0?": "—" if is_voo else ("yes" if r.diff_excludes_zero else "no"),
                "p": "—" if is_voo else r.p_display,
                "folds above VOO": "—" if is_voo else f"{r.share_folds_above_voo:.0%}",
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.time()
    tables = out_dir("tables")
    folds = folds_of(METHODS[VOO_LABEL])
    bad, windows = window_failures(folds)
    bad += choice_failures(folds)

    scores = {m: recorded_val_scores(r, folds) for m, r in METHOD_RUNS.items()}
    switch, walk, wide = p1_2_scores(folds)
    scores[VOL_SWITCH], scores[SWITCH_WALK] = switch, walk
    bad += pick_failures(scores, folds)
    bad += alignment_failures(scores, wide, folds)
    bad += quoted_failures(scores)
    bad += method_failures(scores, wide)

    eff = effective_n(folds, windows)
    voo = scores[VOO_LABEL]
    sources = {VOL_SWITCH: f"P1-2_val_folds.csv: {SWITCH_MODEL}, {SWITCH_CONFIG}"}
    sources[SWITCH_WALK] = f"P1-2_val_folds.csv at P1-2_causal_choice.csv's pick: {SWITCH_MODEL}"
    rows, per_fold = [], []
    order = [(m, "main") for m in MAIN_TABLE] + [(m, "reference") for m in REFERENCE]
    for method, role in order:
        x = scores[method]
        kind, note = SELECTION[method]
        rows.append(
            {
                "method": method,
                "role": role,
                "source": sources.get(method) or f"runs/report/{METHOD_RUNS[method]} fold.json",
                "selection": kind,
                "selection_biased": kind != "none",
                "selection_note": note,
                "n_nonoverlapping_12m_windows": eff["n_nonoverlapping_12m_windows"],
            }
            | intervals(x, None if method == VOO_LABEL else voo)
        )
        per_fold.append(
            pd.DataFrame(
                {
                    "method": method,
                    "role": role,
                    "fold": folds,
                    "val_start": [w[0] for w in windows],
                    "val_end": [w[1] for w in windows],
                    "val_net_sharpe": x.to_numpy(),
                    "voo_val_net_sharpe": voo.to_numpy(),
                    "diff_vs_voo": (x - voo).to_numpy(),
                }
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(tables / "R11-2_val_intervals.csv", index=False)
    pd.concat(per_fold, ignore_index=True).to_csv(tables / "R11-2_val_folds.csv", index=False)

    print("effective n:", json.dumps(eff, indent=1))
    print("Real-time pick, fold B vs the previous choice:", walk_forward_lag(folds))
    print(md_table(section_table(table)))
    print(f"runtime {time.time() - t0:.1f}s")
    if bad:
        print("CHECKS FAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every check passed")


if __name__ == "__main__":
    main()
