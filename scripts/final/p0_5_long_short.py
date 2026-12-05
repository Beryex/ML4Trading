"""P0-5: keep shorting or go long-only? Decided on validation only, then test is run once.

    python scripts/final/p0_5_long_short.py        # about 2 minutes with 4 worker processes

No retraining: every book re-trades saved predictions (``common.retrade_val`` /
``retrade_test``); only the trader's ``symbol_selection_strategy`` (BOTH = long-short, as
reported; BUY_LONG = long-only) or the cost model's ``borrow_rate_annual`` changes.

1. Validation, Linear (v29) and Hybrid (p3b), 80 folds each, long-short and long-only: per fold
   the net Sharpe (``summarize``'s ``net_sharpe``), the annualized volatility of the daily net
   returns, the account's max drawdown and its beta on VOO (OLS of the daily net returns on
   ``common.benchmark()``); their 80-fold means; the paired fold differences (long-short minus
   long-only) with a 95% percentile bootstrap interval (folds resampled with replacement,
   ``common.boot_ci``). Adjacent folds share 11 of their 12 validation months, so a circular
   block bootstrap of ``common.BLOCK`` folds is reported beside it as a sensitivity check.
   The same comparison on the 12 non-overlapping fold subsets: fold index (chronological, 0..79)
   mod 12, so a subset's validation windows abut and never overlap (6 or 7 folds each).
2. The decision rule, per model, on validation only: keep shorting if long-short lowers the
   volatility or the max drawdown with an interval that excludes zero AND its Sharpe is not
   significantly lower (the Sharpe-difference interval does not lie entirely below zero). The
   final model deploys Linear or Hybrid month by month, so it keeps shorting only if BOTH pass.
3. The short leg of the long-short book, alone. A position row belongs to the side it ends on,
   or to the side it closes when it ends flat (``ml4trading.diagnostics.leg_pnl``). Its gross,
   its trading costs (spreads, commissions and any price impact) and borrow, its net; and the
   OLS of its daily return (the short rows' net dollars / the whole account's
   ``equity_before``) on VOO's: annualized alpha, its t, beta.
   Validation: one regression per fold (each fold's own days, never pooled across overlapping
   windows), then the across-fold mean with the same bootstrap intervals. Test: the whole test
   path of each model.
4. Borrow sensitivity, long-short only, borrow_rate_annual in ``BORROW``: the validation
   fold-mean net Sharpe (Linear, Hybrid), with its paired difference to long-only (which holds
   no shorts, so borrow does not touch it) and the decision rule re-applied at that rate; on test
   the net Sharpe, $ vs VOO's end equity and max drawdown (Linear, Hybrid and Selected, whose
   month-by-month choices stay fixed).
5. Test, after the decision: the chosen book of every model. Selected's own run is the
   long-short splice; a long-only Selected re-applies its splice rule (per fold the family with
   the higher validation net Sharpe, ties to Linear) to the long-only validation Sharpes.

Identity checks (exit 1 when one fails): long-short validation per fold == fold.json's
``candidate_val_net_sharpe``; the 80-fold means of long-short and long-only == ``EXPECTED_VAL``
at 4 decimals; every long-short test metric at the reported borrow rate == the run's saved
metrics.json; the splice rule on the long-short validation Sharpes == Selected's choice.json;
VOO's end equity. The leg split must add up to the account's net dollars every period. The
short leg's test dollars against the Initial ML Solution's quoted ones are reported, not
asserted. Writes results/final/tables/P0-5_*.csv.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from common import (
    BLOCK,
    BOOKS,
    DATA,
    FINAL,
    HYBRID,
    LINEAR,
    METHODS,
    VAL_MODELS,
    benchmark,
    boot_ci,
    differing_from_saved,
    fold_predictions,
    folds_of,
    load_run,
    out_dir,
    recorded_val_sharpe,
    retrade_test,
    retrade_val,
    saved_choice,
    val_net_sharpe,
    voo_end_equity,
    with_costs,
    with_trader,
)

from ml4trading.book import POSITION_COLUMNS
from ml4trading.config import TRADING_DAYS_PER_YEAR
from ml4trading.diagnostics import leg_pnl
from ml4trading.metrics import alpha_beta

WORKERS = 4
N_SUBSETS = 12
BORROW = (0.01, 0.03, 0.05)  # the first is the reported rate
METRICS = ("net_sharpe", "annualized_volatility", "max_drawdown", "beta")
TEST_MODELS = {**VAL_MODELS, FINAL: METHODS[FINAL]}
#: 80-fold mean validation net Sharpe (long-short, long-only), as P0-0 reproduced them.
EXPECTED_VAL = {LINEAR: (0.8734, 0.8480), HYBRID: (0.8385, 0.8307)}
#: The short leg on the test path, (gross, net) $, as the Initial ML Solution's G4 quotes it.
QUOTED_SHORT_TEST = {
    LINEAR: (24_886.22, 10_569.68),
    HYBRID: (37_425.68, 22_376.31),
    FINAL: (29_952.19, 15_122.73),
}
TRADING_COSTS = [c for c in POSITION_COLUMNS if c.endswith(("spread", "commission"))]
LEG_STATS = (
    "short_gross",
    "short_trading_costs",
    "short_borrow",
    "short_costs",
    "short_net",
    "short_alpha",
    "short_alpha_t",
    "short_beta",
)
#: The configurations and cost scenarios this experiment adds, against the trial count.
TRIALS = [
    {
        "item": "long-short (BOTH)",
        "kind": "configuration",
        "new_trials": 0,
        "note": "the reported trader setting",
    },
    {
        "item": "long-only (BUY_LONG)",
        "kind": "configuration",
        "new_trials": 0,
        "note": "already among the 12 order-rule variants counted (6 per model)",
    },
    {
        "item": "borrow_rate_annual 0.03",
        "kind": "cost scenario",
        "new_trials": 0,
        "note": "a cost assumption, not a configuration: not a trial",
    },
    {
        "item": "borrow_rate_annual 0.05",
        "kind": "cost scenario",
        "new_trials": 0,
        "note": "a cost assumption, not a configuration: not a trial",
    },
]


# ---------------------------------------------------------------- the short leg


def short_leg(book: pd.DataFrame, positions: pd.DataFrame) -> dict:
    """The short leg's dollars and its daily-return regression on VOO (module docstring, 3)."""
    p = positions
    shares, prev = p["shares"].to_numpy(float), p["prev_shares"].to_numpy(float)
    side = np.where(shares != 0, np.sign(shares), np.sign(prev))
    trading = p[TRADING_COSTS].sum(axis=1)
    if "impact" in p:  # a price-impact book's orders also pay their impact (zero here)
        trading = trading + p["impact"]
    frame = pd.DataFrame(
        {
            "period": p["period"],
            "side": side,
            "gross": p["gross"],
            "trading": trading,
            "borrow": p["borrow"],
        }
    )
    frame["net"] = frame["gross"] - frame["trading"] - frame["borrow"]
    by = frame.groupby(["period", "side"])["net"].sum().unstack(fill_value=0.0)
    by = by.reindex(index=book["period"], columns=[-1.0, 0.0, 1.0], fill_value=0.0)
    if not np.allclose(by.sum(axis=1).to_numpy(), book["net"].to_numpy(), rtol=0, atol=1e-6):
        raise AssertionError("long + short leg dollars != the account's net dollars")
    short = frame[frame["side"] < 0]
    out = {
        "short_gross": float(short["gross"].sum()),
        "short_trading_costs": float(short["trading"].sum()),
        "short_borrow": float(short["borrow"].sum()),
    }
    out["short_costs"] = out["short_trading_costs"] + out["short_borrow"]
    out["short_net"] = out["short_gross"] - out["short_costs"]
    legs = leg_pnl(positions)
    if not (
        math.isclose(out["short_net"], legs["short_net"], abs_tol=1e-6)
        and math.isclose(out["short_gross"], legs["short_gross"], abs_tol=1e-6)
    ):
        raise AssertionError("short leg != ml4trading.diagnostics.leg_pnl")
    out["long_net"] = legs["long_net"]
    equity = book["equity_before"].to_numpy(float)
    ret = np.where(equity > 0, by[-1.0].to_numpy() / np.where(equity > 0, equity, 1.0), 0.0)
    daily = pd.Series(ret, index=book["period"].to_numpy()).groupby(book["session"].to_numpy())
    ab = alpha_beta(daily.sum(), benchmark(DATA), TRADING_DAYS_PER_YEAR)
    out |= {"short_alpha": ab["alpha"], "short_alpha_t": ab["alpha_t"], "short_beta": ab["beta"]}
    out["short_days"] = ab["n_benchmark_periods"]
    return out


# ---------------------------------------------------------------- workers


def _book_metrics(m: dict) -> dict:
    """METRICS of one validation account: an empty book scores net Sharpe 0 (as in train.py)
    and NaN for the rest."""
    return {k: val_net_sharpe(m) if k == "net_sharpe" else m.get(k, np.nan) for k in METRICS}


def _val_chunk(task: tuple[str, str, list[str]]) -> list[dict]:
    """Every validation account of ``folds``: both books, the short leg, the borrow rates."""
    label, run, folds = task
    _, cfg = load_run(run)
    rows = []
    for fold in folds:
        row = {"model": label, "run": run, "fold": fold}
        row["recorded_val_net_sharpe"] = recorded_val_sharpe(run, fold)
        for book_name, strategy in BOOKS.items():
            book, positions, _, m = retrade_val(
                run, fold, with_trader(cfg, symbol_selection_strategy=strategy)
            )
            row["n_days"] = m.get("n_days", 0)
            row |= {f"{book_name}_{k}": x for k, x in _book_metrics(m).items()}
            if book_name == "long_short":
                row |= short_leg(book, positions)
        for rate in BORROW[1:]:
            m = retrade_val(run, fold, with_costs(cfg, borrow_rate_annual=rate))[3]
            row |= {f"long_short_{k}_borrow_{rate}": x for k, x in _book_metrics(m).items()}
        rows.append(row)
    return rows


def spliced_predictions(choice: dict[str, str]) -> pd.DataFrame:
    """Selected's test predictions from its per-fold family ``choice`` (fold -> run)."""
    return pd.concat(
        [fold_predictions(run, fold) for fold, run in choice.items()], ignore_index=True
    )


def _test_task(task: tuple[str, str, str, dict | None]) -> dict:
    """One model's test path: long-short at every borrow rate (the reported one checked against
    the saved metrics, its short leg split off), then the chosen book."""
    label, run, strategy, choice = task
    _, cfg = load_run(run)
    out: dict = {"model": label, "run": run, "borrow": {}, "mismatch": []}
    for rate in BORROW:
        book, positions, _, m = retrade_test(run, with_costs(cfg, borrow_rate_annual=rate))
        out["borrow"][rate] = m
        if rate == cfg.costs.borrow_rate_annual:
            out["mismatch"] = differing_from_saved(run, m)
            out["short_leg"] = short_leg(book, positions)
    if strategy == cfg.trader.symbol_selection_strategy:
        out["chosen"] = out["borrow"][cfg.costs.borrow_rate_annual]
    else:  # another strategy; Selected re-applies its splice rule under it (``choice``)
        preds = None if choice is None else spliced_predictions(choice)
        chosen = with_trader(cfg, symbol_selection_strategy=strategy)
        out["chosen"] = retrade_test(run, chosen, predictions=preds)[3]
    return out


# ---------------------------------------------------------------- statistics


def paired(v: pd.DataFrame, with_block: bool) -> list[dict]:
    """Per metric: both books' means and the paired difference long-short minus long-only."""
    rows = []
    for k in METRICS:
        d = (v[f"long_short_{k}"] - v[f"long_only_{k}"]).to_numpy(float)
        r = {
            "metric": k,
            "n_folds": len(d),
            "mean_long_short": float(v[f"long_short_{k}"].mean()),
            "mean_long_only": float(v[f"long_only_{k}"].mean()),
            "mean_diff": float(d.mean()),
            "ci_lo": None,
            "ci_hi": None,
            "share_folds_diff_positive": float((d > 0).mean()),
        }
        r["ci_lo"], r["ci_hi"] = boot_ci(d)
        if with_block:
            r["block_ci_lo"], r["block_ci_hi"] = boot_ci(d, BLOCK)
        rows.append(r)
    return rows


def rule(rows: list[dict], lo: str = "ci_lo", hi: str = "ci_hi") -> dict:
    """The decision rule (module docstring, 2) on one model's ``paired`` rows. Max drawdown is
    negative, so long-short lowers it when the difference is above zero."""
    by = {r["metric"]: r for r in rows}
    out = {
        "lowers_volatility": by["annualized_volatility"][hi] < 0,
        "lowers_max_drawdown": by["max_drawdown"][lo] > 0,
        "sharpe_significantly_lower": by["net_sharpe"][hi] < 0,
    }
    out["keep_shorting"] = (out["lowers_volatility"] or out["lowers_max_drawdown"]) and not out[
        "sharpe_significantly_lower"
    ]
    return out


def splice_choice(v: pd.DataFrame, book: str) -> dict[str, str]:
    """Selected's rule: per fold, the family with the higher validation net Sharpe of ``book``;
    ties to the first (Linear)."""
    runs = list(VAL_MODELS.values())
    s = v.pivot(index="fold", columns="run", values=f"{book}_net_sharpe")[runs]
    return {f: runs[int(np.argmax(s.loc[f].to_numpy()))] for f in s.index}


# ---------------------------------------------------------------- the tables


def validation_folds(pool) -> pd.DataFrame:
    """One row per (model, fold) validation account (``_val_chunk``), chronological per model,
    with its fold index and its non-overlapping subset."""
    tasks = [(label, run, folds_of(run)[j::2]) for label, run in VAL_MODELS.items() for j in (0, 1)]
    v = pd.DataFrame([r for chunk in pool.map(_val_chunk, tasks) for r in chunk])
    rank = {run: i for i, run in enumerate(VAL_MODELS.values())}
    index = [folds_of(r).index(f) for r, f in zip(v["run"], v["fold"], strict=True)]
    v.insert(3, "fold_index", index)
    v.insert(4, "subset", v["fold_index"] % N_SUBSETS)
    v = v.sort_values(["run", "fold_index"], key=lambda c: c.map(rank) if c.name == "run" else c)
    return v.reset_index(drop=True)


def val_identity_failures(v: pd.DataFrame) -> list[str]:
    """The validation identity checks (module docstring): every long-short fold against its
    recorded Sharpe, both books' 80-fold means, and the splice rule against Selected's own."""
    bad = []
    for label, (exp_ls, exp_lo) in EXPECTED_VAL.items():
        g = v[v["model"] == label]
        if len(g) != 80:
            bad.append(f"{label}: {len(g)} validation folds, expected 80")
        for f, ls, rec in g[["fold", "long_short_net_sharpe", "recorded_val_net_sharpe"]].values:
            if ls != rec:
                bad.append(f"{label} {f}: long-short val {ls} != recorded {rec}")
        for col, exp in (("long_short_net_sharpe", exp_ls), ("long_only_net_sharpe", exp_lo)):
            if round(g[col].mean(), 4) != exp:
                bad.append(f"{label}: mean {col} {g[col].mean():.6f} != {exp}")
    recorded = saved_choice(METHODS[FINAL])
    family_run = {"linear v29": "v29", "nonlinear P3b": "p3b"}
    if splice_choice(v, "long_short") != {c["fold"]: family_run[c["chosen"]] for c in recorded}:
        bad.append("the splice rule on long-short validation != Selected's choice.json")
    return bad


def decide(v: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, bool]:
    """(the paired comparison, the same per non-overlapping subset, the decision rule per model
    and for the final model, whether the final model keeps shorting) on validation only."""
    prow, srow, drow = [], [], []
    for label in VAL_MODELS:
        g = v[v["model"] == label]
        rows = paired(g, with_block=True)
        prow += [{"model": label, **r} for r in rows]
        subset_pass = []
        for s, gs in g.groupby("subset"):
            rs = paired(gs, with_block=False)
            verdict = rule(rs)
            subset_pass.append(verdict["keep_shorting"])
            srow += [
                {
                    "model": label,
                    "subset": int(s),
                    "folds": " ".join(gs["fold"]),
                    **r,
                    "subset_keep_shorting": verdict["keep_shorting"],
                }
                for r in rs
            ]
        iid = rule(rows)
        block = rule(rows, "block_ci_lo", "block_ci_hi")
        drow.append(
            {
                "model": label,
                **iid,
                "keep_shorting_block_bootstrap": block["keep_shorting"],
                "subsets_keep_shorting": int(sum(subset_pass)),
                "n_subsets": len(subset_pass),
            }
        )
    keep = all(d["keep_shorting"] for d in drow)
    drow.append(
        {
            "model": "Final model (Linear or Hybrid per month): both must pass",
            "keep_shorting": keep,
            "keep_shorting_block_bootstrap": all(d["keep_shorting_block_bootstrap"] for d in drow),
        }
    )
    decision = pd.DataFrame(drow).astype({"subsets_keep_shorting": "Int64", "n_subsets": "Int64"})
    return pd.DataFrame(prow), pd.DataFrame(srow), decision, keep


def short_leg_val(v: pd.DataFrame) -> pd.DataFrame:
    """The short leg's fold statistics across each model's validation folds (module docstring,
    3): mean with both bootstrap intervals, median and the share of positive folds."""
    lrow = []
    for label in VAL_MODELS:
        g = v[v["model"] == label]
        for k in LEG_STATS:
            x = g[k].to_numpy(float)
            r = {"model": label, "stat": k, "n_folds": len(x), "mean": float(x.mean())}
            r["ci_lo"], r["ci_hi"] = boot_ci(x)
            r["block_ci_lo"], r["block_ci_hi"] = boot_ci(x, BLOCK)
            r |= {"median": float(np.median(x)), "share_folds_positive": float((x > 0).mean())}
            if k == "short_alpha_t":
                r["share_folds_t_above_1.96"] = float((x > 1.96).mean())
                r["share_folds_t_below_-1.96"] = float((x < -1.96).mean())
            lrow.append(r)
    return pd.DataFrame(lrow)


def short_leg_test(tests: list[dict]) -> pd.DataFrame:
    """The short leg of each model's reported test book, against the quoted dollars."""
    trow = []
    for t in tests:
        sl, m = t["short_leg"], t["borrow"][BORROW[0]]
        q_gross, q_net = QUOTED_SHORT_TEST[t["model"]]
        trow.append(
            {
                "model": t["model"],
                "run": t["run"],
                **sl,
                "account_net_profit": m["net_profit"],
                "quoted_short_gross": q_gross,
                "quoted_short_net": q_net,
                "matches_quoted": round(sl["short_gross"], 2) == q_gross
                and round(sl["short_net"], 2) == q_net,
            }
        )
    return pd.DataFrame(trow)


def borrow_table(tests: list[dict], v: pd.DataFrame, voo_end: float) -> pd.DataFrame:
    """Module docstring, 4: per model and borrow rate, the long-short validation fold mean, its
    paired difference to long-only and the rule re-applied, and the test metrics."""
    brow = []
    for t in tests:
        g = v[v["model"] == t["model"]]
        for rate in BORROW:
            m = t["borrow"][rate]
            val: dict = {"val_fold_mean_net_sharpe": None}
            if len(g):  # the long-short book at this rate against the (borrow-free) long-only
                at = g
                if rate != BORROW[0]:
                    at = g.assign(
                        **{f"long_short_{k}": g[f"long_short_{k}_borrow_{rate}"] for k in METRICS}
                    )
                rows = paired(at, with_block=False)
                sh = rows[0]
                val = {
                    "val_fold_mean_net_sharpe": sh["mean_long_short"],
                    "val_sharpe_diff_vs_long_only": sh["mean_diff"],
                    "val_sharpe_diff_ci_lo": sh["ci_lo"],
                    "val_sharpe_diff_ci_hi": sh["ci_hi"],
                    "val_rule_keep_shorting": rule(rows)["keep_shorting"],
                }
            brow.append(
                {
                    "model": t["model"],
                    "borrow_rate_annual": rate,
                    **val,
                    "test_net_sharpe": m["net_sharpe"],
                    "test_end_equity": m["end_equity"],
                    "test_usd_vs_voo": m["end_equity"] - voo_end,
                    "test_max_drawdown": m["max_drawdown"],
                    "test_total_borrow": m["total_borrow"],
                }
            )
    return pd.DataFrame(brow)


def chosen_test(tests: list[dict], book: str, voo_end: float) -> pd.DataFrame:
    """Module docstring, 5: each model's chosen ``book`` on the test path."""
    keys = ("net_sharpe", "end_equity", "max_drawdown", "annualized_volatility", "beta", "alpha")
    return pd.DataFrame(
        [
            {
                "model": t["model"],
                "book": book,
                **{k: t["chosen"][k] for k in keys},
                "alpha_t": t["chosen"]["alpha_t"],
                "usd_vs_voo": t["chosen"]["end_equity"] - voo_end,
            }
            for t in tests
        ]
    )


# ---------------------------------------------------------------- main


def main() -> None:
    t0 = time.time()
    tables = out_dir("tables")
    for run in TEST_MODELS.values():
        own = load_run(run)[1]
        assert own.trader.symbol_selection_strategy == BOOKS["long_short"], run
        assert own.costs.borrow_rate_annual == BORROW[0], run

    ctx = mp.get_context("spawn")
    with ctx.Pool(WORKERS) as pool:
        v = validation_folds(pool)
        print(f"validation accounts done in {time.time() - t0:.0f}s", flush=True)
        bad = val_identity_failures(v)
        v.to_csv(tables / "P0-5_val_folds.csv", index=False)

        compared, subsets, decision, keep = decide(v)
        compared.to_csv(tables / "P0-5_val_paired.csv", index=False)
        subsets.to_csv(tables / "P0-5_val_subsets.csv", index=False)
        decision.to_csv(tables / "P0-5_decision.csv", index=False)
        chosen_book = "long_short" if keep else "long_only"
        print(compared.round(4).to_string(index=False))
        print(decision.to_string(index=False))
        print(f"DECISION (validation only): final model {chosen_book}", flush=True)

        # -- test, run once after the decision
        choice = None if keep else splice_choice(v, chosen_book)
        tests = pool.map(
            _test_task,
            [
                (label, run, BOOKS[chosen_book], choice if label == FINAL else None)
                for label, run in TEST_MODELS.items()
            ],
        )

    voo_end, failures = voo_end_equity()
    bad += failures
    for t in tests:
        if t["mismatch"]:
            bad.append(f"{t['model']} test long-short != saved metrics: {t['mismatch']}")

    leg_val, leg_test = short_leg_val(v), short_leg_test(tests)
    borrow = borrow_table(tests, v, voo_end)
    leg_val.to_csv(tables / "P0-5_short_leg_val.csv", index=False)
    leg_test.to_csv(tables / "P0-5_short_leg_test.csv", index=False)
    borrow.to_csv(tables / "P0-5_borrow.csv", index=False)
    chosen_test(tests, chosen_book, voo_end).to_csv(tables / "P0-5_test.csv", index=False)
    pd.DataFrame(TRIALS).to_csv(tables / "P0-5_trials.csv", index=False)

    print(leg_val.round(4).to_string(index=False))
    print(leg_test.round(4).to_string(index=False))
    print(borrow.round(4).to_string(index=False))
    print(f"VOO end equity {voo_end:,.2f}; runtime {time.time() - t0:.0f}s")
    if bad:
        print("IDENTITY CHECKS FAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every identity check passed")


if __name__ == "__main__":
    main()
