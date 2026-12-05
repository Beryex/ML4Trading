"""R11-1: 95% intervals for the test-path comparisons of the report's main table.

    .venv/bin/python scripts/final/r11_1_test_intervals.py [--initial-ml-tables DIR]  # about 20 s

Every method of ``common.MAIN_TABLE`` on the test path (2020-01-02 to 2026-08-28, one chained
$20,000 account each): its net Sharpe and its final $ minus VOO's, each with a 95% percentile
interval, and R11-1's paired differences (``PAIRS``), each with its interval, whether that
excludes zero and a two-sided bootstrap p-value. The bootstrap is ``common.resample``'s circular
block bootstrap of the daily after-cost returns (10,000 draws, seed 718), blocks of 20 sessions
(5 and 60 as a sensitivity check). Paired: both series take the same drawn sessions. Final $:
the drawn daily returns compounded from $20,000. This treats the path's daily returns as given,
so it ignores how positions carry across days.

The daily returns are each run's saved backtest/daily.csv ``ret``, net of every cost: the series
``ml4trading.metrics`` takes the net Sharpe of, and each day's change of the saved equity. The
Vol switch's are its test path re-traded through P1-2's own code
(``r5_slide_figures.vol_switch``). Every method sits on VOO's 1,673 sessions. Weekly momentum
has no account value on three of them (2020-01-02, 2026-08-27, 2026-08-28): a drawn session it
has no value on is left out of its Sharpe and compounds at 0, so every method's statistics on
the path as it happened are its reported ones.

Also traces the slides' [−0.84, +1.10] for the Linear-or-Hybrid pick − QQQ (``slide_interval``):
the Initial ML Solution's G7 (``scripts/initial_ml/make_tables.py``), a bootstrap of the 80
calendar months, reproduced here, beside the other readings of it.

Checks (exit 1 if any fails): each run's daily returns give its saved metrics.json net Sharpe
exactly, are its saved equity's daily changes, and compound from $20,000 to its saved end
equity; each method's net Sharpe and $ vs VOO equal P0-0_test_path.csv's where it has a row;
VOO ends at $51,923.77; the Vol switch equals P1-2's tables and the quoted +$107,905 and 1.28;
every bootstrap statistic, on the sessions as they happened, equals the point estimate; the
G7 reproduction rounds to the slides' interval and, with ``--initial-ml-tables`` (the Initial ML
Solution's tables folder, written by ``scripts/initial_ml/make_tables.py``), equals its saved G7
row; without it the reproduction is marked "not checked against the saved G7".
Writes results/final/tables/R11-1_methods.csv, R11-1_paired.csv, R11-1_sensitivity.csv and
R11-1_slide_interval.csv.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from common import (
    CAPITAL,
    DRAWS,
    GRID_PICK,
    LINEAR,
    MAIN_TABLE,
    METHODS,
    MOMENTUM,
    PICK,
    QQQ_LABEL,
    SEED,
    VOL_SWITCH,
    VOO_LABEL,
    account_returns,
    interval,
    out_dir,
    p_text,
    p_two_sided,
    resample,
    saved_daily,
    saved_metrics,
    saved_table,
    voo_end_equity,
)
from r5_slide_figures import QUOTED_SWITCH, vol_switch
from r7_results import INITIAL_ML

from ml4trading.config import TRADING_DAYS_PER_YEAR
from ml4trading.metrics import sharpe
from ml4trading.significance import sharpe_difference_test

#: Circular block lengths in sessions: the main setting first, then the sensitivity check.
MAIN_BLOCK = 20
BLOCKS = (MAIN_BLOCK, 5, 60)
SHARPE, USD = "net Sharpe", "final $"
#: R11-1's paired differences (A, B, metrics), A − B, in the handoff's order. Grid pick − VOO
#: and Weekly momentum − VOO are rows of the first group.
PAIRS = [(m, VOO_LABEL, (SHARPE, USD)) for m in MAIN_TABLE if m != VOO_LABEL] + [
    (PICK, QQQ_LABEL, (SHARPE,)),
    (VOL_SWITCH, PICK, (SHARPE, USD)),
    (PICK, GRID_PICK, (SHARPE,)),
]
#: The slides' interval of the Linear-or-Hybrid pick − QQQ net Sharpe, and the Initial ML
#: Solution's table whose row of that difference it rounds (``saved_g7``, saved to 6 significant
#: digits). G7 drew its pairs from one generator (seed 0), 10,000 draws of the 80 months each;
#: this row is its third, after the pick − VOO and − weekly momentum.
SLIDE_INTERVAL = (-0.84, 1.10)
G7_TABLE = "G7_block_bootstrap_sharpe_diff.csv"
G7_SEED, G7_PAIRS_BEFORE = 0, 2
UNCHECKED = "not checked against the saved G7"


def draw_stats(r: np.ndarray, idx: np.ndarray, capital: float) -> tuple[np.ndarray, np.ndarray]:
    """(net Sharpe, final $) of every bootstrap draw (a row of ``idx``: session indices into the
    daily returns ``r``): the Sharpe as ``ml4trading.metrics.sharpe`` takes it (mean over the
    population std x sqrt(252), 0 for no spread), and ``capital`` compounded. A NaN in ``r`` is
    a session the account has no value on: left out of the Sharpe, compounded at 0."""
    x = r[idx]
    have = ~np.isnan(x)
    x = np.where(have, x, 0.0)
    n = have.sum(axis=1)
    mean = x.sum(axis=1) / n
    std = np.sqrt((np.where(have, x - mean[:, None], 0.0) ** 2).sum(axis=1) / n)
    ratio = np.divide(mean, std, out=np.zeros_like(mean), where=std > 0)
    return ratio * math.sqrt(TRADING_DAYS_PER_YEAR), capital * np.prod(1.0 + x, axis=1)


def summary(estimate: float, d: np.ndarray) -> dict:
    """A statistic's point ``estimate`` and its bootstrap draws ``d``: the 95% interval, whether
    it excludes zero, the two-sided p-value."""
    lo, hi = interval(d)
    p = p_two_sided(d)
    return {
        "estimate": estimate,
        "ci_lo": lo,
        "ci_hi": hi,
        "excludes_zero": bool(lo > 0 or hi < 0),
        "p_value": p,
        "p": p_text(p),
    }


def load_methods() -> tuple[dict[str, pd.Series], dict[str, float], list[str]]:
    """(method -> daily after-cost returns, method -> end equity, failures) of every method of
    ``MAIN_TABLE``, in its order, the Vol switch re-traded (module docstring)."""
    returns, ends, bad = {}, {}, []
    for label, run in MAIN_TABLE.items():
        if run is None:  # the Vol switch
            (_, _, daily, m), failures = vol_switch()
            bad += failures
        else:
            daily, m = saved_daily(run), saved_metrics(run)
        returns[label], failures = account_returns(label, daily, m)
        ends[label] = m["end_equity"]
        bad += failures
    return returns, ends, bad


def reported_failures(returns: dict, ends: dict, voo_end: float) -> list[str]:
    """Each method's net Sharpe and $ vs VOO against P0-0_test_path.csv (by run) and the Vol
    switch's against its quoted values."""
    p00 = saved_table("P0-0_test_path.csv").set_index("run")
    bad = []
    for label, run in MAIN_TABLE.items():
        if run in p00.index:
            row = p00.loc[run]
            got = (sharpe(returns[label]), ends[label] - voo_end)
            if got != (row["net_sharpe"], row["usd_vs_voo"]):
                bad.append(f"{label}: {got} != P0-0 {row['net_sharpe'], row['usd_vs_voo']}")
    usd = ends[VOL_SWITCH] - voo_end
    if (round(usd), round(sharpe(returns[VOL_SWITCH]), 2)) != QUOTED_SWITCH:
        bad.append(f"Vol switch: {usd:+,.2f} vs VOO != quoted {QUOTED_SWITCH}")
    print(f"P0-0 rows checked: {sum(run in p00.index for run in MAIN_TABLE.values())}")
    return bad


def on_calendar(returns: dict[str, pd.Series]) -> tuple[pd.DatetimeIndex, np.ndarray, list[str]]:
    """(VOO's sessions, methods x sessions daily returns with NaN where a method has no value,
    failures where a method has a session VOO has not, or misses one but Weekly momentum)."""
    cal = returns[VOO_LABEL].index
    bad = []
    for label, r in returns.items():
        if not r.index.isin(cal).all() or (label != MOMENTUM and len(r) != len(cal)):
            bad.append(f"{label}: its sessions are not VOO's")
    return cal, np.vstack([r.reindex(cal).to_numpy() for r in returns.values()]), bad


def bootstrap(R: np.ndarray, labels: list[str], block: int) -> dict[str, tuple]:
    """method -> (net Sharpe, final $) draws of every row of ``R``, all on the same draws of
    ``block``-session circular blocks."""
    idx = resample(R.shape[1], block)
    return {label: draw_stats(r, idx, CAPITAL) for label, r in zip(labels, R, strict=True)}


def identity_failures(R: np.ndarray, labels: list[str], returns: dict, ends: dict) -> list[str]:
    """``draw_stats`` on the sessions as they happened against each method's point estimates."""
    idx = np.arange(R.shape[1])[None, :]
    bad = []
    for label, r in zip(labels, R, strict=True):
        s, end = draw_stats(r, idx, CAPITAL)
        if abs(s[0] - sharpe(returns[label])) > 1e-12 or abs(end[0] - ends[label]) > 1e-6:
            bad.append(f"{label}: draw_stats on the path != its point estimates")
    return bad


def effective_n(cal: pd.DatetimeIndex, block: int) -> dict:
    return {
        "n_sessions": len(cal),
        "n_months": cal.to_period("M").nunique(),
        "block": block,
        "n_blocks": -(-len(cal) // block),
    }


def method_rows(returns, ends, draws, cal, block, voo_end) -> list[dict]:
    """Per method: its net Sharpe and $ vs VOO, each with its interval (``summary``)."""
    rows = []
    for label, r in returns.items():
        s, end = draws[label]
        if label == VOO_LABEL:  # the reference: zero on every draw
            usd = {"estimate": 0.0, "ci_lo": None, "ci_hi": None}
        else:
            usd = summary(ends[label] - voo_end, end - draws[VOO_LABEL][1])
        sh = summary(sharpe(r), s)
        rows.append(
            {
                "method": label,
                "run": MAIN_TABLE[label] or "re-traded (P1-2)",
                "start": r.index[0].date(),
                "end": r.index[-1].date(),
                "n_account_sessions": len(r),
                **effective_n(cal, block),
                "net_sharpe": sh["estimate"],
                "net_sharpe_ci_lo": sh["ci_lo"],
                "net_sharpe_ci_hi": sh["ci_hi"],
                "net_sharpe_ci_excludes_zero": sh["excludes_zero"],
                "end_equity": ends[label],
                "usd_vs_voo": usd["estimate"],
                "usd_vs_voo_ci_lo": usd["ci_lo"],
                "usd_vs_voo_ci_hi": usd["ci_hi"],
            }
        )
    return rows


def paired_rows(returns, ends, draws, cal, block) -> list[dict]:
    """Every difference of ``PAIRS``, A − B on the same draws (``summary``)."""
    rows = []
    for a, b, metrics in PAIRS:
        for metric in metrics:
            if metric == SHARPE:
                va, vb, d = sharpe(returns[a]), sharpe(returns[b]), draws[a][0] - draws[b][0]
            else:
                va, vb, d = ends[a], ends[b], draws[a][1] - draws[b][1]
            rows.append(
                {"comparison": f"{a} − {b}", "a": a, "b": b, "metric": metric}
                | {"a_value": va, "b_value": vb}
                | summary(va - vb, d)
                | effective_n(cal, block)
            )
    return rows


def sensitivity_rows(returns, draws, cal, block, paired: list[dict]) -> list[dict]:
    """At one block length: every method's net Sharpe, then every paired difference, each
    numbered by its place (``order``) so the blocks' rows can be put side by side."""
    rows = [
        {"statistic": label, "metric": SHARPE} | summary(sharpe(r), draws[label][0])
        for label, r in returns.items()
    ]
    keys = ["metric", "estimate", "ci_lo", "ci_hi", "excludes_zero", "p_value", "p"]
    rows += [{"statistic": p["comparison"]} | {k: p[k] for k in keys} for p in paired]
    return [{"order": i} | r | effective_n(cal, block) for i, r in enumerate(rows)]


def g7_draws(a: pd.Series, b: pd.Series) -> tuple[float, np.ndarray]:
    """(net Sharpe of ``a`` − ``b``, its draws) as the Initial ML Solution's G7 computes them: on
    the sessions both have, the calendar months resampled with replacement (``np.random
    .default_rng(0)``, one ``integers`` call per draw, after the ``G7_PAIRS_BEFORE`` pairs' draws
    of the same number of months), each drawn month's sessions kept together and paired."""
    j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
    months = j.index.to_period("M")
    blocks = [j[months == p].to_numpy() for p in months.unique()]
    k = len(blocks)
    rng = np.random.default_rng(G7_SEED)
    for _ in range(G7_PAIRS_BEFORE * DRAWS):
        rng.integers(0, k, k)
    d = np.empty(DRAWS)
    for i in range(DRAWS):
        x = np.concatenate([blocks[m] for m in rng.integers(0, k, k)])
        d[i] = sharpe(x[:, 0]) - sharpe(x[:, 1])
    return sharpe(j["a"]) - sharpe(j["b"]), d


def saved_g7(tables: Path) -> dict[str, float]:
    """The Initial ML Solution's G7 row of the Linear-or-Hybrid pick − QQQ, from its tables
    folder, under ``slide_interval``'s keys (G7 saves the share of draws above 0 in %)."""
    g7 = pd.read_csv(tables / G7_TABLE).set_index(["model", "vs"])
    row = g7.loc[(INITIAL_ML[MAIN_TABLE[PICK]], QQQ_LABEL)]
    return {
        "estimate": row["sharpe_diff"],
        "ci_lo": row["ci95_lo"],
        "ci_hi": row["ci95_hi"],
        "share_above_0": row["share_boot_diff_gt0_pct"] / 100,
    }


def slide_interval(returns: dict, main: dict, saved: dict | None) -> tuple[list[dict], list[str]]:
    """The readings of the Linear-or-Hybrid pick − QQQ net Sharpe interval: G7's (reproduced),
    this item's (``main``: the block-20 row), the Jobson-Korkie test's, and the same two for
    Linear (developed) − QQQ; failures where G7 does not round to the slides' interval or
    differs from its ``saved`` row (``saved_g7``; None: not checked, and marked so)."""
    linear = saved_daily(METHODS[LINEAR]).set_index("session")["ret"]
    qqq, pick = returns[QQQ_LABEL], returns[PICK]
    est, d = g7_draws(pick, qqq)
    lo, hi = np.quantile(d, [0.025, 0.975])  # G7's own quantile call
    z = NormalDist().inv_cdf(0.975)
    reproduced = "reproduced" if saved is not None else f"reproduced; {UNCHECKED}"
    rows = [
        {
            "comparison": f"{PICK} − {QQQ_LABEL}",
            "method": f"G7: 80 calendar months resampled iid, seed 0 ({reproduced})",
            "estimate": est,
            "ci_lo": float(lo),
            "ci_hi": float(hi),
            "share_above_0": float((d > 0).mean()),
        },
        {
            "comparison": main["comparison"],
            "method": f"R11-1: circular {MAIN_BLOCK}-session blocks, seed {SEED}",
            "estimate": main["estimate"],
            "ci_lo": main["ci_lo"],
            "ci_hi": main["ci_hi"],
            "p_two_sided": main["p_value"],
        },
    ]
    for label, r in ((PICK, pick), (LINEAR, linear)):
        jk = sharpe_difference_test(r, qqq)
        rows.append(
            {
                "comparison": f"{label} − {QQQ_LABEL}",
                "method": "Jobson-Korkie with Memmel's correction, iid days (normal 95%)",
                "estimate": jk["diff"],
                "ci_lo": jk["diff"] - z * jk["se"],
                "ci_hi": jk["diff"] + z * jk["se"],
                "p_two_sided": jk["p_two_sided"],
            }
        )
    idx = resample(len(linear))
    s_linear, _ = draw_stats(linear.to_numpy(), idx, CAPITAL)
    s_qqq, _ = draw_stats(qqq.to_numpy(), idx, CAPITAL)
    lo, hi = interval(s_linear - s_qqq)
    rows.append(
        {
            "comparison": f"{LINEAR} − {QQQ_LABEL}",
            "method": f"iid days (common.resample, no block), seed {SEED}",
            "estimate": sharpe(linear) - sharpe(qqq),
            "ci_lo": lo,
            "ci_hi": hi,
        }
    )
    g7 = rows[0]
    bad = [
        f"G7 {k} {g7[k]!r} != saved {v}"
        for k, v in (saved or {}).items()
        if f"{g7[k]:.6g}" != f"{v:.6g}"
    ]
    if (round(g7["ci_lo"], 2), round(g7["ci_hi"], 2)) != SLIDE_INTERVAL:
        bad.append(f"G7 [{g7['ci_lo']:.4f}, {g7['ci_hi']:.4f}] does not round to the slides'")
    return rows, bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--initial-ml-tables",
        type=Path,
        help="the Initial ML Solution's tables folder (G7), to check the reproduction against",
    )
    args = ap.parse_args()
    t0 = time.time()
    saved = saved_g7(args.initial_ml_tables) if args.initial_ml_tables else None
    if saved is None:
        print(f"no --initial-ml-tables: the G7 reproduction is {UNCHECKED}")
    voo_end, bad = voo_end_equity()
    returns, ends, failures = load_methods()
    bad += failures + reported_failures(returns, ends, voo_end)
    cal, R, failures = on_calendar(returns)
    labels = list(returns)
    bad += failures + identity_failures(R, labels, returns, ends)
    print(f"inputs and checks: {time.time() - t0:.0f}s")

    methods, paired, sensitivity = [], [], []
    for block in BLOCKS:
        t = time.time()
        draws = bootstrap(R, labels, block)
        rows = paired_rows(returns, ends, draws, cal, block)
        sensitivity += sensitivity_rows(returns, draws, cal, block, rows)
        if block == MAIN_BLOCK:
            methods = method_rows(returns, ends, draws, cal, block, voo_end)
            paired = rows
        print(f"block {block}: {time.time() - t:.0f}s")
    main_pick_qqq = next(p for p in paired if (p["a"], p["b"]) == (PICK, QQQ_LABEL))
    slide, failures = slide_interval(returns, main_pick_qqq, saved)
    bad += failures

    tables = out_dir("tables")
    sens = pd.DataFrame(sensitivity).sort_values(["order", "block"]).drop(columns="order")
    odd = (sens["excludes_zero"] != (sens["p_value"] < 0.05)).sum()
    print(f"rows whose interval and p < 0.05 disagree on zero: {odd} of {len(sens)}")
    out = {
        "R11-1_methods.csv": pd.DataFrame(methods),
        "R11-1_paired.csv": pd.DataFrame(paired),
        "R11-1_sensitivity.csv": sens,
        "R11-1_slide_interval.csv": pd.DataFrame(slide),
    }
    for name, df in out.items():
        df.to_csv(tables / name, index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        cols = ["comparison", "metric", "estimate", "ci_lo", "ci_hi", "excludes_zero", "p"]
        print(out["R11-1_paired.csv"][cols].to_string(index=False))
        print(out["R11-1_slide_interval.csv"].to_string(index=False))
    print(f"runtime {time.time() - t0:.0f}s; tables in {tables}")
    if bad:
        print("DIFFERS:\n  " + "\n  ".join(bad))
        sys.exit(1)
    g7 = "G7 reproduced" + ("" if saved is not None else f" ({UNCHECKED})")
    print(f"every point estimate equals the saved backtests, P0-0 and P1-2; {g7}")


if __name__ == "__main__":
    main()
