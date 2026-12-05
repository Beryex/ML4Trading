"""P2-2: how much MRNA's suspect opening print of 2020-02-27 moves the final model.

    cd scripts/final && ../../.venv/bin/python p2_2_mrna.py

MRNA's first 30-minute bar of 2020-02-27 opens at $35.88 (DATA.md, "Unverified suspect series").
A label is the open-to-open return keyed by its entry session (``ml4trading.periods``), so that
open is the exit of MRNA's 2020-02-26 label and the entry of its 2020-02-27 label: the two
affected labels.

1. Evidence: MRNA's bars and labels around the print, and where the two labels rank.
2. Affected folds. A deploy fit trains on every symbol of the pool; the universe only decides
   what is traded (``ml4trading.train``). So a fold is affected when its deploy fit rows
   [deploy start, fit end] hold either label, whatever its universe. MRNA's membership of each
   fold's universe is recorded too.
3. Refit, for every affected fold of both frozen models (v29, p3b), and of the two unaffected
   folds next to them as a boundary check. Each fold's deploy universe is re-selected and must
   equal universe.json. The deploy model is refitted as the run fitted it: run.json's config
   (no grid, no search, so it is the deploy configuration; it must equal fold.json's
   model_params), the same rows, the same seeds. First nothing is left out: that must reproduce
   predictions.parquet bit for bit. Then the two labels are left out (``exclude_labels``): that
   must fit exactly as many rows fewer as the fold holds labels. The new predictions are written
   to runs/final/mrna/<run>/folds/<F>/.
4. Splice and re-trade the test path. Each model gets its refitted months. The final model
   (sel_final) keeps its month-by-month choices (choice.json, from validation fits this task does
   not refit) and takes the chosen model's refitted month. Each path before the splice must
   reproduce its saved metrics.json exactly.
5. Placebos: steps 3-4 again with the same two sessions' labels of ``PLACEBOS`` other stocks
   left out in place of MRNA's (drawn with seed ``common.SEED``; written to
   runs/final/mrna/placebo/<SYMBOL>/). Leaving out any two rows moves a refit, if only because
   LightGBM's row bagging draws its subsamples by row position; the placebos measure how far.

Writes results/final/tables/P2-2_*.csv; exits 1 if an identity check fails. Feature builds use
at most 4 processes; the fits run one at a time in this process.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from common import (
    DATA,
    FINAL,
    HYBRID,
    LINEAR,
    METHODS,
    ROOT,
    SEED,
    differing_from_saved,
    fold_meta,
    fold_predictions,
    folds_of,
    load_run,
    orders_sent,
    out_dir,
    panel_for,
    retrade_test,
    run_dir_of,
    saved_choice,
    voo_end_equity,
)

from ml4trading.data import load_bars
from ml4trading.features import build as feature_build
from ml4trading.folds import embargoed_end, fold_at
from ml4trading.metrics import sharpe
from ml4trading.models import get_model
from ml4trading.models.learned.risk_adjust import trailing_volatility
from ml4trading.pipeline import load_frames
from ml4trading.selector import select_universe

SYMBOL = "MRNA"
PRINT_SESSION = pd.Timestamp("2020-02-27")
#: The sessions of the labels the 27 Feb open enters: the 26 Feb label exits at it, the 27 Feb
#: label enters at it.
SESSIONS = (pd.Timestamp("2020-02-26"), PRINT_SESSION)
LABELS = [(SYMBOL, s) for s in SESSIONS]
#: How many other stocks' labels of the same sessions are left out instead, one at a time.
PLACEBOS = 5
#: The refitted models; choice.json names them by these keys.
MODELS = {LINEAR: METHODS[LINEAR], HYBRID: METHODS[HYBRID]}
CHOICE_RUNS = {"linear v29": METHODS[LINEAR], "nonlinear P3b": METHODS[HYBRID]}
OUT_RUNS = ROOT / "runs" / "final" / "mrna"
#: At most this many feature-build processes (the package's default is up to 8; the features do
#: not depend on it: ``ml4trading.features.build.build_features``).
WORKERS = 4

_daily_frames = feature_build._daily_frames
feature_build._daily_frames = lambda tasks, workers: _daily_frames(tasks, min(workers, WORKERS))


def changed(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Where two volatility series differ by more than rolling-sum rounding (NaN equals NaN)."""
    return ~np.isclose(a, b, rtol=1e-9, atol=0.0, equal_nan=True)


# ---------------------------------------------------------------- 1. the evidence


def evidence(panel: pd.DataFrame, vol_window: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(MRNA's 30-minute bars 2020-02-26..28, its panel rows around the print with their
    volatility, the facts the section quotes)."""
    bars = load_bars(DATA, [SYMBOL], "2020-02-26", "2020-02-29")
    bars["session"] = bars["ts"].dt.tz_localize(None).dt.normalize()
    day = bars[bars["session"] == PRINT_SESSION].reset_index(drop=True)
    prev_close = float(bars.loc[bars["session"] < PRINT_SESSION, "close"].iloc[-1])
    next_open = float(bars.loc[bars["session"] > PRINT_SESSION, "open"].iloc[0])

    sigma = trailing_volatility(panel, vol_window)
    clean = panel.copy()
    at = [panel.index[(panel["symbol"] == s) & (panel["period"] == p)][0] for s, p in LABELS]
    clean.loc[at, "y"] = np.nan
    sigma_clean = trailing_volatility(clean, vol_window)
    mrna = (panel["symbol"] == SYMBOL).to_numpy()
    rows = panel[mrna & panel["session"].between("2020-02-20", "2020-03-04")].copy()
    rows["sigma"], rows["sigma_without_labels"] = sigma[rows.index], sigma_clean[rows.index]

    y = panel.loc[at, "y"].to_numpy()
    own = panel.loc[mrna, "y"].dropna()
    pool = panel["y"].dropna()
    inflated = mrna & changed(sigma, sigma_clean)
    ratio = sigma[inflated] / sigma_clean[inflated]
    opened = float(day["open"].iloc[0])
    facts = {
        "close_2020-02-26": prev_close,
        "open_2020-02-27": opened,
        "gap_vs_prev_close": opened / prev_close - 1,
        "first_bar_high": float(day["high"].iloc[0]),
        "first_bar_low": float(day["low"].iloc[0]),
        "first_bar_close": float(day["close"].iloc[0]),
        "first_bar_volume": float(day["volume"].iloc[0]),
        "second_bar_open": float(day["open"].iloc[1]),
        "max_high_after_first_bar": float(day["high"].iloc[1:].max()),
        "min_low_2020-02-27": float(day["low"].min()),
        "close_2020-02-27": float(day["close"].iloc[-1]),
        "open_2020-02-28": next_open,
        "exit_px_2020-02-26_is_the_print": bool(panel.loc[at[0], "exit_px"] == opened),
        "open_px_2020-02-27_is_the_print": bool(panel.loc[at[1], "open_px"] == opened),
        "label_2020-02-26": float(y[0]),
        "label_2020-02-27": float(y[1]),
        "sigma_2020-02-26": float(sigma[at[0]]),
        "sigma_2020-02-27": float(sigma[at[1]]),
        "scaled_label_2020-02-26": float(y[0] / sigma[at[0]]),
        "scaled_label_2020-02-27": float(y[1] / sigma[at[1]]),
        "rank_of_label_2020-02-26_among_mrna_labels_from_top": int((own > y[0]).sum() + 1),
        "rank_of_label_2020-02-27_among_mrna_labels_from_bottom": int((own < y[1]).sum() + 1),
        "n_mrna_labels": int(len(own)),
        "pool_labels_below_label_2020-02-27": int((pool < y[1]).sum()),
        "n_pool_labels": int(len(pool)),
        "mrna_rows_whose_sigma_reads_the_labels": int(inflated.sum()),
        "first_such_session": str(panel.loc[inflated, "session"].min().date()),
        "last_such_session": str(panel.loc[inflated, "session"].max().date()),
        "max_sigma_ratio_with_vs_without": float(ratio.max()),
        "median_sigma_ratio_with_vs_without": float(np.median(ratio)),
    }
    return bars.drop(columns="session"), rows, facts


def placebo_symbols(panel: pd.DataFrame, vol_window: int) -> list[str]:
    """``PLACEBOS`` stocks other than MRNA, drawn with seed ``SEED`` among those whose labels of
    both SESSIONS a fit can use (a finite label and volatility), sorted."""
    sigma = trailing_volatility(panel, vol_window)
    usable = panel["period"].isin(SESSIONS).to_numpy() & np.isfinite(panel["y"] / sigma)
    counts = panel.loc[usable, "symbol"].value_counts()
    candidates = sorted(s for s in counts.index[counts == len(SESSIONS)] if s != SYMBOL)
    rng = np.random.default_rng(SEED)
    return sorted(rng.choice(candidates, size=PLACEBOS, replace=False).tolist())


# ---------------------------------------------------------------- 2-3. the folds and the refits


def fold_plan(run: str, sessions: list) -> pd.DataFrame:
    """Every fold of ``run``: its deploy fit window (the fit end recomputed and checked against
    fold.json), which of LABELS it holds, and whether MRNA is in its universe."""
    _, cfg = load_run(run)
    rows = []
    for name in folds_of(run):
        fj = fold_meta(run, name)
        fold = fold_at(pd.Timestamp(fj["boundary"]), cfg.folds)
        fit_end = embargoed_end(fold.deploy[1], sessions, cfg.folds.embargo_days)
        if str(fit_end.date()) != fj["fit_end"]:
            raise RuntimeError(f"{run} {name}: fit end {fit_end.date()} != {fj['fit_end']}")
        universe = json.loads((run_dir_of(run) / "folds" / name / "universe.json").read_text())
        held = [fold.deploy[0] <= s <= fit_end for s in SESSIONS]
        rows.append(
            {
                "fold": name,
                "deploy_start": str(fold.deploy[0].date()),
                "fit_end": fj["fit_end"],
                "test": " .. ".join(fj["test"]),
                "holds_label_2020-02-26": held[0],
                "holds_label_2020-02-27": held[1],
                "labels_held": sum(held),
                "mrna_in_universe": SYMBOL in universe,
            }
        )
    plan = pd.DataFrame(rows)
    affected = plan.index[plan["labels_held"] > 0]
    neighbours = [i for i in (affected.min() - 1, affected.max() + 1) if 0 <= i < len(plan)]
    plan["role"] = "unaffected"
    plan.loc[affected, "role"] = "refit"
    plan.loc[neighbours, "role"] = "boundary check"
    return plan


def deploy_fit(cfg, frames, pool, sessions, boundary, exclude=None):
    """(universe, fit rows, the universe's test predictions) of one fold's deploy fit, as
    ``ml4trading.train`` makes it."""
    fold = fold_at(boundary, cfg.folds)
    fit_end = embargoed_end(fold.deploy[1], sessions, cfg.folds.embargo_days)
    universe = select_universe(frames.panel, fold.deploy, cfg.selector, pool)
    if not universe:
        raise RuntimeError(f"{fold.name}: empty universe")
    model = get_model(cfg.method)(**cfg.model)
    result = model.fit_predict_fold(
        frames, (pd.Timestamp(fold.deploy[0]), fit_end), fold.test, exclude_labels=exclude
    )
    preds = result.predictions
    gated = preds[preds["symbol"].isin(set(universe))].reset_index(drop=True)
    return universe, result.n_fit_rows, gated


def compare(before: pd.DataFrame, after: pd.DataFrame) -> pd.DataFrame:
    """One fold's predictions before and after, matched on (period, symbol); both must hold
    the same rows."""
    m = before.merge(after, on=["period", "symbol"], how="outer", suffixes=("_before", "_after"))
    if m[["prediction_before", "prediction_after"]].isna().any().any():
        raise RuntimeError("the refit predicts other rows than the saved fold")
    m["delta"] = m["prediction_after"] - m["prediction_before"]
    return m


def top_sets_changed(m: pd.DataFrame, top: int) -> int:
    """How many periods' ``top`` highest or ``top`` lowest predictions changed membership."""
    n = 0
    for _, g in m.groupby("period"):
        sets = []
        for col in ("prediction_before", "prediction_after"):
            order = g.sort_values(col, kind="stable")["symbol"]
            sets.append((set(order.iloc[:top]), set(order.iloc[-top:])))
        n += sets[0] != sets[1]
    return n


def refit_model(label: str, run: str, exclusions: dict[str, list], bad: list[str]):
    """(fold plan, one row per (exclusion, refitted fold), every changed prediction of the
    MRNA exclusion, the refitted months' predictions by exclusion and fold) of one model; the
    boundary folds are refitted for the MRNA exclusion only. Identity failures go to ``bad``."""
    meta, cfg = load_run(run)
    if meta["grid"] or "hpo" in meta:
        raise RuntimeError(f"{run}: a run with a grid or a search deploys per-fold choices")
    t0 = time.time()
    pool, frames = load_frames(cfg, DATA)
    print(f"{label}: frames built in {time.time() - t0:.0f}s", flush=True)
    sessions = sorted(frames.panel["session"].unique())
    plan = fold_plan(run, sessions)
    rows, changes, refits = [], [], {name: {} for name in exclusions}
    for _, f in plan[plan["role"] != "unaffected"].iterrows():
        fj = fold_meta(run, f["fold"])
        boundary = pd.Timestamp(fj["boundary"])
        saved = fold_predictions(run, f["fold"])
        saved_u = json.loads((run_dir_of(run) / "folds" / f["fold"] / "universe.json").read_text())
        t1 = time.time()
        universe, n_fit, again = deploy_fit(cfg, frames, pool, sessions, boundary)
        identity = {
            "model_params_match": fj["model_params"] == cfg.model,
            "universe_matches_saved": universe == saved_u,
            "refit_reproduces_saved": again.equals(saved),
        }
        bad += [f"{label} {f['fold']}: {k}" for k, ok in identity.items() if not ok]
        names = list(exclusions) if f["role"] == "refit" else [SYMBOL]
        for name in names:
            _, n_fit_out, after = deploy_fit(
                cfg, frames, pool, sessions, boundary, exclusions[name]
            )
            checks = {"fit_rows_dropped_as_held": bool(n_fit - n_fit_out == f["labels_held"])}
            if f["role"] == "boundary check":
                checks["boundary_fold_unchanged"] = after.equals(saved)
            bad += [f"{label} {f['fold']} {name}: {k}" for k, ok in checks.items() if not ok]
            m = compare(saved, after)
            d = m["delta"].abs()
            mrna = m["symbol"] == SYMBOL
            rows.append(
                {
                    "model": label,
                    "exclusion": name,
                    **f.to_dict(),
                    **identity,
                    **checks,
                    "n_fit_rows": n_fit,
                    "n_fit_rows_without_labels": n_fit_out,
                    "n_predictions": len(m),
                    "n_changed": int((d > 0).sum()),
                    "max_abs_delta": float(d.max()),
                    "mean_abs_delta": float(d.mean()),
                    "median_abs_prediction_before": float(m["prediction_before"].abs().median()),
                    "max_abs_delta_mrna": float(d[mrna].max()) if mrna.any() else np.nan,
                    "n_periods": int(m["period"].nunique()),
                    "periods_with_top_or_bottom_n_changed": top_sets_changed(
                        m, cfg.trader.number_of_symbols_to_buy
                    ),
                }
            )
            if f["role"] != "refit":
                continue
            refits[name][f["fold"]] = after
            out = OUT_RUNS if name == SYMBOL else OUT_RUNS / "placebo" / name
            out = out / run / "folds" / f["fold"]
            out.mkdir(parents=True, exist_ok=True)
            after.to_parquet(out / "predictions.parquet", index=False)
            (out / "fit.json").write_text(json.dumps(rows[-1], indent=2, default=str) + "\n")
            if name == SYMBOL:
                changes.append(m[d > 0].assign(model=label, fold=f["fold"]))
        mine = rows[-len(names)]
        ok = all(identity.values()) and all(
            r.get("fit_rows_dropped_as_held") and r.get("boundary_fold_unchanged", True)
            for r in rows[-len(names) :]
        )
        print(
            f"{label} {f['fold']} ({f['role']}): fit rows {n_fit} -> "
            f"{mine['n_fit_rows_without_labels']}, MRNA: {mine['n_changed']}/{len(saved)} "
            f"predictions changed, max |d| {mine['max_abs_delta']:.2e}; {len(names)} "
            f"exclusion(s), checks {'ok' if ok else 'FAILED'}, {time.time() - t1:.0f}s",
            flush=True,
        )
    del frames
    return plan.assign(model=label), pd.DataFrame(rows), changes, refits


# ---------------------------------------------------------------- 4. splice and re-trade


def spliced(run: str, refits: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The run's test predictions with the refitted months in place of the saved ones."""
    return pd.concat(
        [refits.get(f, fold_predictions(run, f)) for f in folds_of(run)], ignore_index=True
    )


def check_final_months(bad: list[str]) -> list[dict]:
    """choice.json, after checking that each of the final model's saved months is the chosen
    model's saved month (else splicing the chosen model's refit would not be the final model)."""
    run = METHODS[FINAL]
    choice = saved_choice(run)
    for c in choice:
        src = CHOICE_RUNS[c["chosen"]]
        if not fold_predictions(run, c["fold"]).equals(fold_predictions(src, c["fold"])):
            bad.append(f"{FINAL} {c['fold']}: saved month is not {src}'s")
    return choice


def final_refits(choice: list[dict], refits: dict[str, dict]) -> dict[str, pd.DataFrame]:
    """The final model's refitted months: each month the refit of the model choice.json chose
    (``refits``: run -> fold -> predictions)."""
    out = {}
    for c in choice:
        src = refits[CHOICE_RUNS[c["chosen"]]]
        if c["fold"] in src:
            out[c["fold"]] = src[c["fold"]]
    return out


def in_months(sessions: pd.Series, months: list[str]) -> pd.Series:
    """Whether each session lies in the refitted test months (``months``: YYYY-MM, a run)."""
    first = pd.Timestamp(months[0] + "-01")
    last = pd.Timestamp(months[-1] + "-01") + pd.offsets.MonthEnd(0)
    return sessions.between(first, last)


def mrna_trades(label: str, path: str, positions: pd.DataFrame, months: list[str]) -> list[dict]:
    """MRNA's trading in a book: over the refitted months and over the whole path."""
    costs = [
        c for c in positions.columns if c.endswith(("_spread", "_commission")) or c == "borrow"
    ]
    out = []
    mrna = positions[positions["symbol"] == SYMBOL]
    for window, p in (
        ("refitted months", mrna[in_months(mrna["period"], months)]),
        ("whole path", mrna),
    ):
        held = p[p["shares"] != 0]
        out.append(
            {
                "model": label,
                "path": path,
                "window": window,
                "periods_long": int((held["shares"] > 0).sum()),
                "periods_short": int((held["shares"] < 0).sum()),
                "orders": int(orders_sent(p).sum()),
                "gross_pnl": float(p["gross"].sum()),
                "net_pnl": float(p["gross"].sum() - p[costs].sum().sum()),
                "first_held": str(held["period"].min().date()) if len(held) else "",
                "last_held": str(held["period"].max().date()) if len(held) else "",
            }
        )
    return out


def book_sides(positions: pd.DataFrame) -> pd.Series:
    """Per period, the names held after its trades with their side, as one sorted string."""
    held = positions[positions["shares"] != 0]
    side = held["symbol"] + np.where(held["shares"] > 0, "+", "-")
    return side.groupby(held["period"]).agg(lambda s: " ".join(sorted(s)))


def mrna_shares(positions: pd.DataFrame, periods: pd.Index) -> pd.Series:
    """MRNA's shares after each of ``periods``' trades (0 when not held)."""
    p = positions[positions["symbol"] == SYMBOL].set_index("period")["shares"]
    return p.reindex(periods, fill_value=0)


def compare_books(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    """How the books before and after differ: the periods holding other names or sides, and
    the periods with MRNA on another side (or held in one only) or in another number of
    shares."""
    s0, s1 = book_sides(before), book_sides(after)
    periods = s0.index.union(s1.index)
    differs = s0.reindex(periods, fill_value="") != s1.reindex(periods, fill_value="")
    m0, m1 = mrna_shares(before, periods), mrna_shares(after, periods)
    side = np.sign(m0) != np.sign(m1)
    return {
        "periods": len(periods),
        "periods_holding_other_names_or_sides": int(differs.sum()),
        "first_such_period": str(periods[differs].min().date()) if differs.any() else "",
        "last_such_period": str(periods[differs].max().date()) if differs.any() else "",
        "periods_mrna_held_before": int((m0 != 0).sum()),
        "periods_mrna_held_after": int((m1 != 0).sum()),
        "periods_mrna_side_differs": int(side.sum()),
        "first_mrna_side_difference": str(periods[side].min().date()) if side.any() else "",
        "last_mrna_side_difference": str(periods[side].max().date()) if side.any() else "",
        "periods_mrna_shares_differ": int((m0 != m1).sum()),
    }


def path_row(m: dict, daily: pd.DataFrame, voo_end: float, months: list[str]) -> dict:
    inside = in_months(daily["session"], months)
    return {
        "net_sharpe": m["net_sharpe"],
        "end_equity": m["end_equity"],
        "usd_vs_voo": m["end_equity"] - voo_end,
        "max_drawdown": m["max_drawdown"],
        "annualized_return": m["annualized_return"],
        "annualized_volatility": m["annualized_volatility"],
        "n_trades": m["n_trades"],
        "total_costs": m["total_spread_cost"] + m["total_commission"] + m["total_borrow"],
        "net_sharpe_refitted_months": sharpe(daily.loc[inside, "ret"]),
        "net_sharpe_other_months": sharpe(daily.loc[~inside, "ret"]),
    }


def main() -> None:
    t0 = time.time()
    tables = out_dir("tables")
    bad: list[str] = []
    voo_end, voo_bad = voo_end_equity()
    bad += voo_bad

    _, cfg = load_run(METHODS[LINEAR])
    panel = panel_for(cfg)[1]
    vol_window = int(cfg.model["vol_window"])
    bars, label_rows, facts = evidence(panel, vol_window)
    bars.to_csv(tables / "P2-2_mrna_bars.csv", index=False)
    label_rows.to_csv(tables / "P2-2_mrna_labels.csv", index=False)
    pd.Series(facts, dtype=object).to_csv(tables / "P2-2_evidence.csv", header=["value"])
    print(json.dumps(facts, indent=1, default=str), flush=True)
    placebos = placebo_symbols(panel, vol_window)
    print(f"placebo stocks: {placebos}", flush=True)
    exclusions = {SYMBOL: LABELS} | {s: [(s, d) for d in SESSIONS] for s in placebos}

    plans, fold_rows, changes, refits = [], [], [], {}
    for label, run in MODELS.items():
        plan, rows, ch, rf = refit_model(label, run, exclusions, bad)
        plans.append(plan)
        fold_rows.append(rows)
        changes += ch
        refits[run] = rf
    if not plans[0].drop(columns="model").equals(plans[1].drop(columns="model")):
        bad.append("the two models' fold plans differ")
    plan = pd.concat(plans, ignore_index=True)
    plan.to_csv(tables / "P2-2_folds.csv", index=False)
    fold_rows = pd.concat(fold_rows, ignore_index=True)
    fold_rows.to_csv(tables / "P2-2_refits.csv", index=False)
    changes = pd.concat(changes, ignore_index=True)
    order = changes["delta"].abs().sort_values(ascending=False, kind="stable").index
    cols = ["model", "fold", "period", "symbol", "prediction_before", "prediction_after", "delta"]
    top = changes.loc[order, cols].groupby("model", sort=False).head(10)
    top.to_csv(tables / "P2-2_top_changes.csv", index=False)

    months = sorted(f.removeprefix("F") for f in refits[METHODS[LINEAR]][SYMBOL])
    choice = check_final_months(bad)
    runs = {**MODELS, FINAL: METHODS[FINAL]}
    paths, trades, books = [], [], []
    for label, run in runs.items():
        _, pos0, daily0, m0 = retrade_test(run)
        if diff := differing_from_saved(run, m0):
            bad.append(f"{label}: before path != saved metrics: {diff}")
        before = path_row(m0, daily0, voo_end, months)
        paths.append({"model": label, "exclusion": "none (as reported)", **before})
        trades += mrna_trades(label, "before", pos0, months)
        for name in exclusions:
            by_run = {r: refits[r][name] for r in MODELS.values()}
            months_in = final_refits(choice, by_run) if run == METHODS[FINAL] else by_run[run]
            _, pos1, daily1, m1 = retrade_test(run, predictions=spliced(run, months_in))
            for daily, m in ((daily0, m0), (daily1, m1)):
                if sharpe(daily["ret"]) != m["net_sharpe"]:
                    bad.append(f"{label} {name}: daily net Sharpe != metrics' net Sharpe")
            after = path_row(m1, daily1, voo_end, months)
            delta = {f"delta_{k}": after[k] - before[k] for k in after}
            diff_books = compare_books(pos0, pos1)
            mine = fold_rows[(fold_rows["exclusion"] == name) & (fold_rows["role"] == "refit")]
            if run != METHODS[FINAL]:
                mine = mine[mine["model"] == label]
            paths.append(
                {
                    "model": label,
                    "exclusion": name,
                    "refitted_months": len(months_in),
                    **after,
                    **delta,
                    # the final model's months come from both models' refits: all of them here
                    "mean_abs_delta_prediction": float(
                        np.average(mine["mean_abs_delta"], weights=mine["n_predictions"])
                    ),
                    **diff_books,
                }
            )
            if name == SYMBOL:
                trades += mrna_trades(label, "after", pos1, months)
                books.append({"model": label, **diff_books})
    paths = pd.DataFrame(paths)
    paths.to_csv(tables / "P2-2_test_path.csv", index=False)
    trades, books = pd.DataFrame(trades), pd.DataFrame(books)
    trades.to_csv(tables / "P2-2_mrna_trades.csv", index=False)
    books.to_csv(tables / "P2-2_books.csv", index=False)
    placebo = paths[~paths["exclusion"].isin([SYMBOL, "none (as reported)"])]
    keys = ["delta_net_sharpe", "delta_usd_vs_voo", "delta_max_drawdown"]
    spread = placebo.groupby("model", sort=False)[keys].agg(["min", "median", "max"])
    spread.columns = [f"{k}_{s}" for k, s in spread.columns]
    mrna = paths[paths["exclusion"] == SYMBOL].set_index("model")[keys]
    summary = mrna.join(spread).reset_index()
    summary.to_csv(tables / "P2-2_placebo_summary.csv", index=False)

    pd.set_option("display.width", 240)
    print(plan.groupby(["model", "role", "mrna_in_universe"]).size().to_string())
    show = ["model", "exclusion", "net_sharpe", "usd_vs_voo", "max_drawdown", *keys]
    print(paths[show + ["mean_abs_delta_prediction"]].to_string(index=False))
    print(summary.to_string(index=False))
    print(trades.to_string(index=False))
    print(books.to_string(index=False))
    print(top.to_string(index=False))
    print(f"runtime {time.time() - t0:.0f}s")
    if bad:
        print("IDENTITY CHECKS FAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every identity check passed")


if __name__ == "__main__":
    main()
