"""P1-1: fewer stocks per fold. Restrict each traded window to the M names ranked best by a
trailing criterion and hold at most k a day; decided on validation, then test is run once.

    cd scripts/final && ../../.venv/bin/python p1_1_fewer_stocks.py   # about 6 minutes, 4 workers

No retraining: every book re-trades saved predictions (``common.retrade_val`` /
``retrade_test``); only the predictions a book may act on and the trader's
``number_of_symbols_to_buy`` change.

1. The restriction. At the start of each traded window -- a validation account's validation
   window (its first calendar day, fold.json's ``val[0]``) and each month of the test path
   (``test[0]``) -- the names of that window's saved predictions (the fold's universe, selected
   on data before the window) are ranked by a criterion c, highest first (ties by symbol, a name
   without a value last), and the first M are the window's tradable names: every other name's
   predictions are dropped, so the usual daily rule (top k by |prediction|, proportional, at most
   70% per name, gross at most 100%, whole shares, the cost gate) runs inside that set with
   ``number_of_symbols_to_buy`` = k. A held name outside a new month's set is sold at the month's
   first session. c reads the K = 390 panel's sessions strictly before the window's first day
   (so before its first session, and for a validation account before the validation window):
   * ``mom_12_1``, the 12-1 momentum of Jegadeesh & Titman (1993, "Returns to buying winners
     and selling losers", Journal of Finance 48(1)): the close of the last session before
     (start - 1 month) over the close of the last session before (start - 12 months), minus 1
     -- the return over the 11 months ending a month before the window, the most recent month
     skipped. Split-adjusted closes, dividends left out; a session's close is its last 30-minute
     bar's close.
   * ``dollar_volume``: the median, over the sessions in [start - 12 months, start), of the
     session's close x volume (the universe selector's own dollar volume, ml4trading.selector).
   Grid (fixed before any run, 12 per model): c in CRITERIA x M in (10, 20, 50) x k in (5, 10).
2. Validation: every configuration's 80 validation accounts per model (Linear = v29, Hybrid =
   p3b), each scored as train.py scores a candidate (``common.val_net_sharpe``), and the baseline
   (no restriction, k = 10: the reported rule). Per configuration: the 80-fold mean, its paired
   difference to the baseline with 95% percentile intervals (folds resampled iid, and the
   circular block bootstrap of 12 folds, ``common.boot_ci``) and the share of folds above the
   baseline (``common.versus_baseline``).
3. Choices, on validation only, per model: (a) the configuration of the 12 with the best 80-fold
   mean; (b) the causal choice over the 13 candidates, the baseline first and then the grid in
   its order: month B deploys the candidate with the highest mean over folds F2020-01 .. B, ties
   to the earlier candidate (the Initial ML Solution's Part 6 rule, ``common.causal_choice``).
4. Test, once: (a) and (b) of each model over the test path, one $20,000 account; the causal
   path trades each month's test predictions under that month's candidate (its set and its k,
   through ``score_book``'s per-period ``traders``). Beside them the baseline as reported.

Identity checks (exit 1 when one fails): the baseline's validation Sharpe == fold.json's
``candidate_val_net_sharpe`` in every fold; the baseline's test path (through the same code,
every period's trader given) == the run's saved metrics.json; every criterion read only
sessions before its window's first traded session, from closes at most ``MAX_STALE_DAYS`` old;
VOO's end equity. Writes results/final/tables/P1-1_*.csv.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from common import (
    LINEAR,
    METHODS,
    VAL_MODELS,
    baseline_val_failures,
    choices,
    fold_meta,
    fold_predictions,
    folds_of,
    load_run,
    new_rule_trials,
    out_dir,
    panel_for,
    retrade_test,
    retrade_val,
    retraded_failures,
    test_path,
    test_plans,
    test_table,
    val_accounts,
    val_net_sharpe,
    val_predictions,
    voo_end_equity,
    with_trader,
)

from ml4trading.pipeline import window_periods

WORKERS = 4
MAX_STALE_DAYS = 7  # a criterion's closes: at most this many calendar days before their date
CRITERIA = ("mom_12_1", "dollar_volume")
SIZES = (10, 20, 50)  # M
HOLDS = (5, 10)  # k
BASELINE = "baseline (all names, k10)"
#: label -> (criterion, M, k); the baseline restricts nothing and holds the reported 10.
GRID = {f"{c} M{m} k{k}": (c, m, k) for c in CRITERIA for m in SIZES for k in HOLDS if k <= m}
CANDIDATES = {BASELINE: (None, None, 10), **GRID}  # the causal choice's order


# ---------------------------------------------------------------- the criteria


def daily_frames(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(close, close x volume): session x symbol, from the K = 390 panel."""
    wide = panel.pivot(index="session", columns="symbol", values=["close", "volume"])
    return wide["close"], wide["close"] * wide["volume"]


def last_close(close: pd.DataFrame, day: pd.Timestamp) -> tuple[pd.Series, pd.Series]:
    """Each name's close on its last session strictly before ``day``, and that session."""
    before = close[close.index < day]
    return before.ffill().iloc[-1], before.apply(pd.Series.last_valid_index)


def criterion(
    name: str, close: pd.DataFrame, dollar_volume: pd.DataFrame, start: pd.Timestamp
) -> tuple[pd.Series, pd.Timestamp, int]:
    """(each name's value of criterion ``name`` as of a window starting ``start``, the latest
    session read, the oldest close's age in days at its date) -- module docstring, 1."""
    if name == "mom_12_1":
        recent, at_recent = last_close(close, start - pd.DateOffset(months=1))
        early, at_early = last_close(close, start - pd.DateOffset(months=12))
        stale = max(
            (start - pd.DateOffset(months=1) - at_recent).dt.days.max(),
            (start - pd.DateOffset(months=12) - at_early).dt.days.max(),
        )
        return recent / early - 1.0, max(at_recent.max(), at_early.max()), int(stale)
    if name == "dollar_volume":
        rows = dollar_volume[
            (dollar_volume.index >= start - pd.DateOffset(months=12))
            & (dollar_volume.index < start)
        ]
        return rows.median(), rows.index.max(), 0
    raise ValueError(f"unknown criterion {name!r}")


def top_names(scores: pd.Series, m: int) -> list[str]:
    """The ``m`` names with the highest score (ties by symbol, a name without one last),
    sorted alphabetically."""
    s = scores.astype(float)
    order = sorted(s.index, key=lambda n: (np.isnan(s[n]), -s[n] if s[n] == s[n] else 0.0, n))
    return sorted(order[:m])


def restricted_sets(run: str) -> tuple[dict, pd.DataFrame, list[str]]:
    """({(window, fold): {(criterion, M): names}}, the table of every set, failures) for the
    run's validation windows and test months."""
    _, cfg = load_run(run)
    _, panel, _ = panel_for(cfg)
    close, dollar_volume = daily_frames(panel)
    sets, rows, bad = {}, [], []
    for fold in folds_of(run):
        fj = fold_meta(run, fold)
        for window, preds in (
            ("val", val_predictions(run, fold)),
            ("test", fold_predictions(run, fold)),
        ):
            start = pd.Timestamp(fj[window][0])
            first_session = preds["period"].min()  # the window's first predicted session
            names = sorted(preds["symbol"].unique())
            per = {}
            for c in CRITERIA:
                scores, last_read, stale = criterion(c, close[names], dollar_volume[names], start)
                if not last_read < start <= first_session:
                    bad.append(f"{fold} {window} {c}: read {last_read.date()}, starts {start}")
                if stale > MAX_STALE_DAYS:
                    bad.append(f"{fold} {window} {c}: a close {stale} days old")
                for m in SIZES:
                    per[c, m] = top_names(scores, m)
                    rows.append(
                        {
                            "fold": fold,
                            "window": window,
                            "start": str(start.date()),
                            "first_traded_session": str(first_session.date()),
                            "last_session_read": str(last_read.date()),
                            "max_days_since_close": stale,
                            "criterion": c,
                            "M": m,
                            "n_universe": len(names),
                            "n_without_value": int(scores.isna().sum()),
                            "names": " ".join(per[c, m]),
                            "min_value_kept": float(scores[per[c, m]].min()),
                        }
                    )
            sets[window, fold] = per
    return sets, pd.DataFrame(rows), bad


# ---------------------------------------------------------------- workers


def restrict(preds: pd.DataFrame, names: list[str] | None) -> pd.DataFrame:
    return preds if names is None else preds[preds["symbol"].isin(set(names))]


def _val_chunk(task: tuple[str, str, list[str], dict]) -> list[dict]:
    """Every candidate's validation account of ``folds`` (``sets``: the run's,
    ``restricted_sets``)."""
    label, run, folds, sets = task
    _, cfg = load_run(run)
    rows = []
    for fold in folds:
        preds = val_predictions(run, fold)
        for name, (c, m, k) in CANDIDATES.items():
            names = None if c is None else sets["val", fold][c, m]
            trader = with_trader(cfg, number_of_symbols_to_buy=k)
            metrics = retrade_val(run, fold, trader, predictions=restrict(preds, names))[3]
            rows.append(
                {
                    "model": label,
                    "fold": fold,
                    "config": name,
                    "criterion": c or "none",
                    "M": m,
                    "k": k,
                    "val_net_sharpe": val_net_sharpe(metrics),
                    "n_days": metrics.get("n_days", 0),
                }
            )
    return rows


def _test_task(task: tuple[str, str, str, dict[str, str], dict]) -> dict:
    """One test path: each fold's test month restricted and held as ``plan`` (fold ->
    candidate) says (``sets``: the run's, ``restricted_sets``); every period's trader given
    (``score_book``'s ``traders``)."""
    label, run, path, plan, sets = task
    _, cfg = load_run(run)
    _, panel, _ = panel_for(cfg)
    preds, traders = [], {}
    for fold, name in plan.items():
        c, m, k = CANDIDATES[name]
        names = None if c is None else sets["test", fold][c, m]
        preds.append(restrict(fold_predictions(run, fold), names))
        trader = with_trader(cfg, number_of_symbols_to_buy=k).trader
        traders |= dict.fromkeys(window_periods(panel, fold_meta(run, fold)["test"]), trader)
    preds = pd.concat(preds, ignore_index=True)
    metrics = retrade_test(run, cfg, predictions=preds, traders=traders)[3]
    return {"model": label, "run": run, "path": path, "plan": plan, "metrics": metrics}


# ---------------------------------------------------------------- main


def main() -> None:
    t0 = time.time()
    tables = out_dir("tables")
    folds = folds_of(METHODS[LINEAR])
    sets, bad, set_rows = {}, [], []
    for label, run in VAL_MODELS.items():
        own = load_run(run)[1]
        assert own.trader.number_of_symbols_to_buy == 10 and folds_of(run) == folds, run
        sets[run], table, failures = restricted_sets(run)
        set_rows.append(table.assign(model=label))
        bad += [f"{label}: {f}" for f in failures]
    set_table = pd.concat(set_rows, ignore_index=True)
    set_table.insert(0, "model", set_table.pop("model"))
    set_table.to_csv(tables / "P1-1_sets.csv", index=False)
    print(f"restricted sets done in {time.time() - t0:.0f}s", flush=True)

    with mp.get_context("spawn").Pool(WORKERS) as pool:
        v = val_accounts(pool, _val_chunk, folds, sets)
        print(f"validation accounts done in {time.time() - t0:.0f}s", flush=True)
        bad += baseline_val_failures(v, BASELINE)
        v.to_csv(tables / "P1-1_val_folds.csv", index=False)
        spec = pd.DataFrame.from_dict(CANDIDATES, "index", columns=["criterion", "M", "k"])
        summ, causal = choices(v, folds, CANDIDATES, BASELINE, spec.fillna({"criterion": "none"}))
        summ.to_csv(tables / "P1-1_val_summary.csv", index=False)
        causal.to_csv(tables / "P1-1_causal_choice.csv", index=False)
        print(summ.round(4).to_string(index=False))

        # -- test, once, after the choices
        plans = test_plans(summ, causal, folds, BASELINE, "causal choice (13 candidates)")
        tasks = [(label, run, path, plan, sets[run]) for label, run, path, plan in plans]
        tests = pool.map(_test_task, tasks)

    voo_end, failures = voo_end_equity()
    bad += failures + retraded_failures(tests)
    test = test_table(tests, summ, folds, BASELINE, voo_end)
    test.to_csv(tables / "P1-1_test.csv", index=False)
    new_rule_trials(GRID, BASELINE).to_csv(tables / "P1-1_trials.csv", index=False)
    print(test.round(4).to_string(index=False))
    print(f"test path {test_path(METHODS[LINEAR])}; VOO end equity {voo_end:,.2f}")
    print(f"runtime {time.time() - t0:.0f}s")
    if bad:
        print("IDENTITY CHECKS FAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every identity check passed")


if __name__ == "__main__":
    main()
