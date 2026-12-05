"""P2-1: the deflated Sharpe ratio of the final model, with the updated trial count.

    python scripts/final/p2_1_dsr.py [--pilot-root <snapshot>/results/field_eval]
        # about 2 minutes, 4 worker processes

The pilot root defaults to $ML4T_PILOT_ROOT, else this repository's results/field_eval.

The deflated Sharpe ratio (Bailey & Lopez de Prado 2014, ``ml4trading.significance``) of
Selected (developed), the final model, on its test path (run ``sel_final``, 2020-01-02 ..
2026-08-28, its saved daily net returns), beside Linear and Hybrid (developed), for each trial
count the reports have used: 51 (the original), 63 (the last submission), 103 (through P1-2)
and 107 (now, with P1-2's controls), and for the sensitivities below. Every DSR is
``ml4trading.compare.compare``'s, the tool the reports used (each run against buy-and-hold QQQ,
whose paired test is not used here), with one trials file per set
(``runs/final/p2_1/trials_<set>.txt``: the ANNUALIZED 80-fold mean validation net Sharpe of
every trial, one per line). The trial Sharpes are validation fold means, not test
Sharpes; the tool takes their standard deviation (ddof 1) as that of the trials' Sharpe
estimates.

The trial list, one row per configuration scored on validation (tables/P2-1_trials.csv):

1. 51 development trials: the values of runs/dev/trials_val_sharpes_all.txt (the file the
   reported DSR read; 6 decimals, read only), each matched to the one candidate of the causal
   recipe choice (``causal_all``'s ``splice.candidates``) whose 80 recorded validation scores
   (``common.recorded_val_sharpe``) average to it at 6 decimals. The candidate left unmatched
   (the nonlinear grid) is listed but not counted; adding it is a sensitivity.
2. 12 order-rule variants: ``VARIANTS`` of scripts/field_eval/order_rule_variants_val.py x
   Linear / Hybrid (developed), every fold's validation account re-traded
   (``common.retrade_val``) and checked fold by fold against the pilot's saved
   order_rule_variants/val_<model>.csv. Their ``base`` rows are the same configurations as the
   development trials v29 and p3b; the running count counts them anyway.
3. 4 in P0-1: rules A and B x the two models, the 80-fold mean at ``DECISION_USERS`` = 0 users:
   the condition every other trial and the tested Sharpe are measured under (no price impact), so
   the trials' dispersion compares like with like; there A and B equal Base, i.e. v29 and p3b
   again, and the running count counts them anyway. Dropping these 6 repeats (with item 2's
   ``base`` rows) is a sensitivity. Their values at 10..10,000 users belong to other cost
   scenarios and are sensitivities.
4. 24 in P1-1, 12 in P1-2 and 4 in P1-2's controls (P1-2c: the 2 matched static mixes): every
   new rule of the task's ``*_trials.csv`` x the two models, from its ``*_val_summary.csv``.
   Dropping P1-2's 12 volatility switches (and their 4 mixes) is a sensitivity.

Checks (exit 1 when one fails): every development value matches exactly one candidate; the
order-rule ``base`` equals fold.json's recorded score in every fold and every variant equals the
pilot's CSV in every fold; P0-1, P1-1, P1-2 and P1-2c give 4, 24, 12 and 4 trials; each
method's daily returns span the test path (1,673 sessions) and give its saved net Sharpe
exactly, and v29's and p3b's equal those of the development runs the reported DSR was computed
on; the 51 set is the original file. With that file the tool's DSR for v29 and p3b is
compared with the reported 0.66 and 0.69 (a difference is printed and tabled, not patched).

Writes results/final/tables/P2-1_trials.csv, P2-1_dsr.csv (every trial set x method),
P2-1_reproduction.csv and P2-1_order_rule_val.csv.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    CAUSAL,
    FINAL,
    HYBRID,
    LINEAR,
    METHODS,
    QQQ_LABEL,
    ROOT,
    TABLES,
    VAL_MODELS,
    baseline_val_failures,
    fold_scores,
    folds_of,
    load_run,
    out_dir,
    retrade_val,
    run_dir_of,
    saved_metrics,
    test_path,
    val_accounts,
    val_net_sharpe,
    with_trader,
)
from p1_4_val_vs_test import DEV, family, val_scores

from ml4trading.compare import compare, load_returns, read_trials

sys.path.insert(0, str(ROOT / "scripts" / "field_eval"))
from order_rule_variants_val import VARIANTS  # noqa: E402

WORKERS = 4
DEFAULT_ROOT = Path(os.environ.get("ML4T_PILOT_ROOT", ROOT / "results" / "field_eval"))
#: The 51 development trials' fold means, as the reported DSR read them.
TRIALS_51 = DEV / "trials_val_sharpes_all.txt"
#: Where each set's trials file is written (git-ignored).
TRIALS_FILES = ROOT / "runs" / "final" / "p2_1"
#: The pilot's file name of each model's order-rule variants (order_rule_variants_val.py's).
PILOT_NAMES = {LINEAR: "v29", HYBRID: "P3b"}
#: The development runs the reported DSR was computed on, for each developed model.
DEV_RUNS = {LINEAR: "v29-v24-a00003", HYBRID: "p3b-hybrid-30"}
#: The DSR with the 51 trials as the reports give it (2 decimals).
REPORTED_51 = {LINEAR: 0.66, HYBRID: 0.69}
#: P0-1's user counts, and the one its decision was made at.
USERS = (0, 10, 100, 1000, 10000)
DECISION_USERS = 0
#: Each source -> the running count it first entered.
COUNTS = {
    "development": 51,
    "order-rule variants": 63,
    "P0-1": 103,
    "P1-1": 103,
    "P1-2": 103,
    "P1-2c": 107,
}
EXPECTED = {
    "development": 51,
    "order-rule variants": 12,
    "P0-1": 4,
    "P1-1": 24,
    "P1-2": 12,
    "P1-2c": 4,
}
#: The new rules' tasks, each read by ``task_trials``.
NEW_RULE_TASKS = ("P1-1", "P1-2", "P1-2c")
DSR_METHODS = (FINAL, LINEAR, HYBRID)


def candidate_means(folds: list[str]) -> dict[str, float]:
    """Every causal-choice candidate's mean of its 80 recorded validation scores
    (``p1_4_val_vs_test.val_scores``)."""
    names = load_run(METHODS[CAUSAL])[0]["splice"]["candidates"]
    return {name: float(np.mean(s.to_numpy())) for name, s in val_scores(names, folds).items()}


def development_trials(means: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """(the 51 development trials in the file's order, the candidates no value matched,
    failures). A trial's value is the file's; it must equal its candidate's fold mean (``means``)
    at the file's 6 decimals, and match no other candidate."""

    def row(source: str, name: str, value: float, note: str) -> dict:
        return {
            "source": source,
            "model": family(name),
            "configuration": name,
            "val_mean_net_sharpe": value,
            "note": note,
        }

    rows, bad, used = [], [], set()
    for token in TRIALS_51.read_text().split():
        hits = [n for n, m in means.items() if f"{m:.6f}" == token]
        if len(hits) != 1 or hits[0] in used:
            bad.append(f"development value {token}: candidates {hits}")
            continue
        used.add(hits[0])
        note = f"fold mean recomputed {means[hits[0]]!r}"
        rows.append(row("development", hits[0], float(token), note))
    note = "a causal-choice candidate scored on validation, not in the 51"
    rest = [row("not counted", n, m, note) for n, m in means.items() if n not in used]
    return pd.DataFrame(rows), pd.DataFrame(rest), bad


def _val_chunk(task: tuple[str, str, list[str], dict]) -> list[dict]:
    """Every order-rule variant's validation account of ``folds``."""
    label, run, folds, variants = task
    _, cfg = load_run(run)
    rows = []
    for fold in folds:
        for name, over in variants.items():
            metrics = retrade_val(run, fold, with_trader(cfg, **over))[3]
            rows.append(
                {
                    "model": label,
                    "fold": fold,
                    "config": name,
                    "val_net_sharpe": val_net_sharpe(metrics),
                }
            )
    return rows


def variant_name(name: str) -> str:
    over = ", ".join(f"{k}={v}" for k, v in VARIANTS[name].items())
    return f"{name}: {over}" if over else name


def order_rule_trials(
    v: pd.DataFrame, folds: list[str], pilot_root: Path
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """(the 12 order-rule trials, every fold beside the pilot's saved score, failures)."""
    rows, checks, bad = [], [], baseline_val_failures(v, "base")
    for label in VAL_MODELS:
        scores = fold_scores(v, label, folds, VARIANTS)
        path = pilot_root / "order_rule_variants" / f"val_{PILOT_NAMES[label]}.csv"
        pilot = pd.read_csv(path).set_index("fold").loc[folds, list(VARIANTS)]
        for name in VARIANTS:
            equal = scores[name] == pilot[name]
            n_differ = int((~equal).sum())
            if n_differ:
                bad.append(f"{label} {name}: {n_differ} folds differ from {path}")
            checks.append(
                pd.DataFrame(
                    {
                        "model": label,
                        "fold": folds,
                        "variant": name,
                        "val_net_sharpe": scores[name].to_numpy(),
                        "pilot_val_net_sharpe": pilot[name].to_numpy(),
                        "equal": equal.to_numpy(),
                    }
                )
            )
            note = "re-traded; " + (
                f"differs from the pilot's CSV in {n_differ} folds"
                if n_differ
                else "equals the pilot's CSV in every fold"
            )
            if name == "base":
                note += f"; the same configuration as development trial {DEV_RUNS[label]}"
            rows.append(
                {
                    "source": "order-rule variants",
                    "model": label,
                    "configuration": variant_name(name),
                    "val_mean_net_sharpe": float(scores[name].mean()),
                    "note": note,
                }
            )
    return pd.DataFrame(rows), pd.concat(checks, ignore_index=True), bad


def p0_1_values() -> pd.DataFrame:
    """(model, rule) x users: rules A and B's 80-fold mean validation net Sharpe in P0-1."""
    g = pd.read_csv(TABLES / "P0-1_grid.csv")
    g = g[g["method"].isin(VAL_MODELS) & g["rule"].isin(["A", "B"])]
    g = g[g["val_mean_net_sharpe"].notna()]
    by_users = g.pivot(index=["method", "rule"], columns="users", values="val_mean_net_sharpe")
    return by_users.loc[[(label, rule) for label in VAL_MODELS for rule in "AB"], list(USERS)]


def p0_1_trials(by_users: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, rule), values in by_users.iterrows():
        others = ", ".join(f"N={n}: {values[n]:.4f}" for n in USERS if n != DECISION_USERS)
        rows.append(
            {
                "source": "P0-1",
                "model": label,
                "configuration": f"rule {rule}",
                "val_mean_net_sharpe": float(values[DECISION_USERS]),
                "note": f"at N = {DECISION_USERS} users (no impact, as the others); {others}",
            }
        )
    return pd.DataFrame(rows)


def task_trials(task: str) -> pd.DataFrame:
    """A task's new rules (``new_trials`` > 0 in its trials table) on both models."""
    items = pd.read_csv(TABLES / f"{task}_trials.csv")
    new = items.loc[items["new_trials"] > 0, "item"]
    s = pd.read_csv(TABLES / f"{task}_val_summary.csv")
    s = s[s["config"].isin(set(new))]
    return pd.DataFrame(
        {
            "source": task,
            "model": s["model"],
            "configuration": s["config"],
            "val_mean_net_sharpe": s["val_mean_net_sharpe"],
            "note": f"{task}_val_summary.csv",
        }
    )


def trial_sets(trials: pd.DataFrame, by_users: pd.DataFrame) -> dict[str, tuple[str, list]]:
    """{file key: (description, the set's annualized trial Sharpes)}."""
    counted = trials[trials["trial"].notna()]

    def values(rows: pd.DataFrame) -> list[float]:
        return [float(x) for x in rows["val_mean_net_sharpe"]]

    def at_users(n: int) -> list[float]:
        rows = counted.copy()
        p0 = rows["source"] == "P0-1"
        rule = rows.loc[p0, "configuration"].str.removeprefix("rule ")
        rows.loc[p0, "val_mean_net_sharpe"] = [
            by_users.loc[(m, r), n] for m, r in zip(rows.loc[p0, "model"], rule, strict=True)
        ]
        return values(rows)

    # development trials v29 and p3b again: the order-rule base rows, and P0-1's rules A and B
    # (at N = DECISION_USERS = 0 users they equal Base, to the last bits of the fold mean)
    base = (counted["source"] == "order-rule variants") & counted["configuration"].eq("base")
    repeat = base | (counted["source"] == "P0-1")
    sets = {
        "51": ("51 (original)", values(counted[counted["counted_in"] <= 51])),
        "63": ("63 (last submission)", values(counted[counted["counted_in"] <= 63])),
        "103": ("103 (through P1-2)", values(counted[counted["counted_in"] <= 103])),
        "107": (f"107 (now; P0-1 at N = {DECISION_USERS})", values(counted)),
    }
    for n in USERS:
        if n != DECISION_USERS:
            sets[f"107_users{n}"] = (f"107, P0-1 at N = {n}", at_users(n))
    sets["101_distinct"] = (
        "101: 107 less the 6 repeats of v29 and p3b (2 order-rule base rows, P0-1's 4)",
        values(counted[~repeat]),
    )
    no_switch = counted[counted["source"] != "P1-2"]
    sets["95_no_p1_2"] = ("95: 107 less P1-2's 12 switches", values(no_switch))
    neither = no_switch[no_switch["source"] != "P1-2c"]
    sets["91_no_p1_2_or_mixes"] = (
        "91: 107 less the 12 switches and their 4 mixes",
        values(neither),
    )
    sets["108_all"] = ("108: 107 plus the nonlinear grid", values(trials))
    return sets


def deflated_block(label: str, trials: Path) -> dict:
    """``compare``'s deflated block of ``label``'s run with the trials file ``trials`` (the run
    against buy-and-hold QQQ, whose paired test is not used here)."""
    return compare(run_dir_of(METHODS[label]), run_dir_of(METHODS[QQQ_LABEL]), trials)["deflated"]


def deflated(sets: dict[str, tuple[str, list]]) -> pd.DataFrame:
    """``deflated_block`` for every set x method, with the set's trial moments."""
    TRIALS_FILES.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, (name, values) in sets.items():
        path = TRIALS_FILES / f"trials_{key}.txt"
        path.write_text("".join(f"{x!r}\n" for x in values))
        x = np.asarray(values)
        moments = {
            "trial_set": name,
            "n_trials": len(x),
            "trial_mean": float(x.mean()),
            "trial_std": float(x.std(ddof=1)),
            "trial_max": float(x.max()),
        }
        for label in DSR_METHODS:
            d = deflated_block(label, path)
            rows.append(
                moments
                | {
                    "method": label,
                    "run": METHODS[label],
                    "test_net_sharpe": d["sharpe"],
                    "skew": d["skew"],
                    "kurtosis": d["kurtosis"],
                    "n_obs": d["n_obs"],
                    "expected_max_sharpe": d["expected_max_sharpe"],
                    "dsr": d["dsr"],
                    "trials_file": str(path.relative_to(ROOT)),
                }
            )
    return pd.DataFrame(rows)


def return_failures(dsr: pd.DataFrame) -> list[str]:
    """Each method's daily returns: the same 1,673 sessions inside the test path, and the
    Sharpe every DSR of ``dsr`` used equal to its saved net Sharpe; v29's and p3b's equal to the
    development runs'."""
    bad = []
    first, last = (pd.Timestamp(d) for d in test_path(METHODS[LINEAR]))
    sessions = load_returns(run_dir_of(METHODS[LINEAR])).index
    if len(sessions) != 1673 or sessions[0] < first or sessions[-1] > last:
        bad.append(f"{LINEAR}: {len(sessions)} sessions {sessions[0]} .. {sessions[-1]}")
    for label in DSR_METHODS:
        run = METHODS[label]
        if not load_returns(run_dir_of(run)).index.equals(sessions):
            bad.append(f"{label}: not {LINEAR}'s sessions")
        used = set(dsr.loc[dsr["method"] == label, "test_net_sharpe"])
        if used != {saved_metrics(run)["net_sharpe"]}:
            bad.append(f"{label}: Sharpe {used} != saved {saved_metrics(run)['net_sharpe']!r}")
    for label, name in DEV_RUNS.items():
        if not load_returns(run_dir_of(METHODS[label])).equals(load_returns(DEV / name)):
            bad.append(f"{label}: daily returns differ from runs/dev/{name}")
    return bad


def reproduction() -> pd.DataFrame:
    """The tool on the original 51-trial file, beside the reported DSR."""
    rows = []
    for label, reported in REPORTED_51.items():
        d = deflated_block(label, TRIALS_51)
        rows.append(
            {
                "method": label,
                "run": METHODS[label],
                "n_trials": d["n_trials"],
                "trials_file": str(TRIALS_51),
                "expected_max_sharpe": d["expected_max_sharpe"],
                "dsr": d["dsr"],
                "reported_dsr": reported,
                "difference": d["dsr"] - reported,
                "reproduced_at_2_decimals": round(d["dsr"], 2) == reported,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--pilot-root",
        type=Path,
        default=DEFAULT_ROOT,
        help="the pilot's results/field_eval (order_rule_variants/val_<model>.csv)",
    )
    args = ap.parse_args()
    t0 = time.time()
    tables = out_dir("tables")
    folds = folds_of(METHODS[LINEAR])
    dev, uncounted, bad = development_trials(candidate_means(folds))
    print(f"development trials: {len(dev)}; not in the 51: {list(uncounted['configuration'])}")

    with mp.get_context("spawn").Pool(WORKERS) as pool:
        inputs = dict.fromkeys(VAL_MODELS.values(), VARIANTS)
        v = val_accounts(pool, _val_chunk, folds, inputs)
    print(f"order-rule validation accounts done in {time.time() - t0:.0f}s", flush=True)
    order, checks, failures = order_rule_trials(v, folds, args.pilot_root)
    bad += failures
    checks.to_csv(tables / "P2-1_order_rule_val.csv", index=False)

    by_users = p0_1_values()
    parts = [dev, order, p0_1_trials(by_users), *map(task_trials, NEW_RULE_TASKS)]
    trials = pd.concat(parts, ignore_index=True)
    if (found := trials["source"].value_counts().to_dict()) != EXPECTED:
        bad.append(f"trials per source {found}, expected {EXPECTED}")
    trials.insert(0, "trial", pd.array(range(1, len(trials) + 1), dtype="Int64"))
    trials.insert(1, "counted_in", trials["source"].map(COUNTS).astype("Int64"))
    trials = pd.concat([trials, uncounted], ignore_index=True)
    trials.to_csv(tables / "P2-1_trials.csv", index=False)

    sets = trial_sets(trials, by_users)
    if sets["51"][1] != read_trials(TRIALS_51):
        bad.append("the 51 set is not the original trials file")
    dsr = deflated(sets)
    dsr.to_csv(tables / "P2-1_dsr.csv", index=False)
    bad += return_failures(dsr)
    rep = reproduction()
    rep.to_csv(tables / "P2-1_reproduction.csv", index=False)

    wide = dsr.pivot(index="trial_set", columns="method", values="dsr")[list(DSR_METHODS)]
    moments = dsr.groupby("trial_set", sort=False)[
        ["n_trials", "trial_std", "trial_max", "expected_max_sharpe"]
    ].first()
    print(moments.join(wide).loc[moments.index].round(4).to_string())
    print(dsr.groupby("method", sort=False)[["test_net_sharpe", "skew", "kurtosis"]].first())
    print(rep.round(4).to_string(index=False))
    if not rep["reproduced_at_2_decimals"].all():
        print("NOTE: the reported DSR is not reproduced at 2 decimals (reported, not patched)")
    print(f"runtime {time.time() - t0:.0f}s")
    if bad:
        print("CHECKS FAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every check passed")


if __name__ == "__main__":
    main()
