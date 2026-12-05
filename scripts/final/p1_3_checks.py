"""P1-3, parts 3 and 4 (run by ``p1_3_drift.py``): the 27 Nov 2026 half session, and what the
pilot's nightly data pull changes in the November fold.

3. Every day after Thanksgiving is a half session (seven 30-minute bars, 09:30 .. 12:30). The row
   of the NEXT session reads its bars. Per name of that month's universe and per fit column, the
   row's z-score against the same name's 20 previous rows (all normal sessions; +-inf for a
   column those rows hold constant, the session-length columns), and its cross-sectional median.
   The "session-sensitive" columns: median |z| at least ``SENSITIVE_Z``, same sign, on at least
   ``SENSITIVE_YEARS`` of the six backtest half sessions. Then the next session's book against
   its 20 previous sessions (top-10 median |prediction|, shorts in the top 10, mean prediction)
   and a counterfactual: the sensitive columns of that row replaced by each name's median of its
   20 previous rows, predicted again by the same fold model. 2026: the pilot's 30 Nov run and its
   recommendation (recs/2026-11-30.csv) against the book the order rule makes of the
   counterfactual.
4. The live runs of 19, 27 and 30 Nov each fit the November fold on that evening's data_live.
   Their predictions for the same sessions; each run's model applied to today's data_live inputs
   (a row that differs is a row whose inputs changed since that evening) and what that does to
   the run's own recommendation; the dataset's and data_live's features on the rows both hold
   (only split-rescaled symbols may differ); the validation rows, their recorded net Sharpe and
   that Sharpe re-scored on today's data (also without the dividends the extension added twice);
   the coefficients; and the extension's own logs (rescaled symbols, dividends added).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import p1_3_inputs as I
import pandas as pd
from common import (
    DATA,
    TOL,
    fold_meta,
    fold_predictions,
    load_run,
    md_table,
    recorded_val_sharpe,
    run_dir_of,
    test_predictions,
    val_net_sharpe,
)

from ml4trading.config import BENCHMARK, SESSION_MINUTES
from ml4trading.data import all_symbols, load_bars, load_dividends
from ml4trading.models import get_model
from ml4trading.models.learned.linear import LinearArtifact
from ml4trading.periods import build_panel, nyse_sessions
from ml4trading.pipeline import score_book, window_periods
from ml4trading.trader import target_weights

BASELINE = 20
SENSITIVE_Z = 1.0
SENSITIVE_YEARS = 5


# ---------------------------------------------------------------------------------- 3. half day


def _year_inputs(n: pd.Timestamp, ref, live, nov_run: Path, live_preds):
    """(frames, run dir, fold, predictions) behind the row of session ``n``: the backtest's, or
    the live ones (the pilot's November fold)."""
    if n > I.REF[1]:
        return live, nov_run, I.NOV_FOLD, live_preds
    return ref, run_dir_of(I.V29), f"F{n:%Y-%m}", test_predictions(I.V29)


def _book_stats(preds: pd.DataFrame, n: pd.Timestamp, base) -> dict:
    days = preds[preds["period"].isin([*base, n])]
    t = I.top_median(days) * 1e4
    p = days.set_index(["period", "symbol"])["prediction"]
    shorts = (p.loc[I.top_names(p)] < 0).groupby(level="period").sum()
    mean = p.groupby(level="period").mean() * 1e4
    return {
        "top10_median_bp": t[n],
        "top10_median_bp_prev20": t[base].median(),
        "top10_ratio": t[n] / t[base].median(),
        "top10_pct_rank_vs_prev20": (t[base] < t[n]).mean() * 100,
        "shorts_in_top10": int(shorts[n]),
        "shorts_in_top10_prev20_median": shorts[base].median(),
        "mean_pred_bp": mean[n],
        "mean_pred_bp_prev20_median": mean[base].median(),
    }


def _counterfactual(src, n, base, universe, model_dir: Path, sensitive: list[str], preds):
    """The row of ``n`` predicted as it is and with ``sensitive`` replaced by each name's median
    of ``base``: (actual, counterfactual) predictions of the universe, its realized returns, and
    the reconstruction's largest gap to the saved predictions."""
    rows = src[src["period"] == n]
    med = src[src["period"].isin(base)].groupby("symbol")[sensitive].median()
    cf = rows.copy()
    cf[sensitive] = med.reindex(cf["symbol"]).to_numpy()
    act, _, _ = I.decompose(model_dir, rows)
    alt, _, _ = I.decompose(model_dir, cf)
    saved = preds[preds["period"] == n].set_index(["period", "symbol"])["prediction"]
    gap = float((act.reindex(saved.index) - saved).abs().max() * 1e4)
    keep = act.index.get_level_values("symbol").isin(universe)
    y = rows.set_index(["period", "symbol"])["y"]
    return act[keep].dropna(), alt[keep].dropna(), y, gap


def _name_z(x: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Each name's z-score of its row ``x`` against its ``base`` rows (ddof 1); a column the
    name's base holds constant gives +-inf where the row differs (the session-length columns)
    and 0 where it does not."""
    mean, sd = base.mean(), base.std()
    dev = x - mean
    z = dev / sd.where(sd > 0)
    flat = sd.eq(0).reindex_like(z).fillna(False)
    return z.mask(flat & dev.ne(0), np.sign(dev) * np.inf).mask(flat & dev.eq(0), 0.0)


def _signed_realized_bp(pred: pd.Series, y: pd.Series) -> float:
    """The top 10's mean of sign(prediction) x realized return (equal weights), in bp."""
    top = pred.abs().nlargest(I.TOP).index
    return float((np.sign(pred[top]) * y.reindex(top)).mean() * 1e4)


def half_day(ref, live, live_preds, nov_run: Path, recs: Path, tables: Path) -> list[str]:
    cols = I.fit_columns()
    days = I.half_days(end=str(live["period"].max().date()))
    sessions = nyse_sessions()
    years, zmed, shift = [], {}, {}
    for h, n in zip(days, I.next_sessions(days), strict=True):
        src, run, fold, preds = _year_inputs(n, ref, live, nov_run, live_preds)
        if not (src["period"] == n).any():
            continue
        universe = I.fold_universe(run, fold)
        model = LinearArtifact.load(run / "folds" / fold / "model")
        base = list(sessions[sessions < n][-BASELINE:])
        u = src[src["symbol"].isin(universe)]
        x = u[u["period"] == n].set_index("symbol")[cols]
        b = u[u["period"].isin(base)].groupby("symbol")[cols]
        zmed[h.year] = _name_z(x, b).median()
        # the same move in the fold model's units, times its coefficient and the period's m_t
        m_t = src.loc[src["period"] == n, "sigma"].median()
        moved = ((x - b.median()) / model.std[cols]).median()
        shift[h.year] = moved * pd.Series(model.coef, index=model.feature_names())[cols] * m_t
        years.append((h, n, src, run, fold, preds, universe, base, u["bars"][u["period"] == n]))
    past = [h.year for h, n, *_ in years if n <= I.REF[1]]  # the backtest's half sessions
    z, contrib = pd.DataFrame(zmed), pd.DataFrame(shift) * 1e4
    zp = z[past]
    sign = np.sign(zp.median(axis=1))
    agree = (zp.abs() >= SENSITIVE_Z) & np.sign(zp).eq(sign, axis=0)
    sensitive = list(z.index[agree.sum(axis=1) >= SENSITIVE_YEARS])
    feat = z.rename(columns=lambda y: f"z_{y}").assign(
        z_past_median=zp.median(axis=1),
        sensitive=z.index.isin(sensitive),
        common_shift_bp_past_median=contrib[past].median(axis=1),
        **{f"common_shift_bp_{y}": contrib[y] for y in contrib if y not in past},
    )
    feat = feat.reindex(feat["z_past_median"].abs().sort_values(ascending=False).index)
    feat.index.name = "feature"
    feat.reset_index().to_csv(tables / "P1-3_half_day_features.csv", index=False)

    rows, book = [], None
    for h, n, src, run, fold, preds, universe, base, nbars in years:
        act, alt, y, gap = _counterfactual(
            src, n, base, universe, run / "folds" / fold / "model", sensitive, preds
        )
        top_a, top_c = set(act.abs().nlargest(I.TOP).index), set(alt.abs().nlargest(I.TOP).index)
        rows.append(
            {
                "half_day": h.date(),
                "next_session": n.date(),
                "bars_read_min": nbars.min(),
                "bars_read_max": nbars.max(),
                **_book_stats(preds, n, base),
                "cf_top10_median_bp": float(alt.abs().nlargest(I.TOP).median() * 1e4),
                "cf_shorts_in_top10": int((alt.loc[list(top_c)] < 0).sum()),
                "cf_mean_pred_bp": float(alt.mean() * 1e4),
                "top10_overlap_with_cf": len(top_a & top_c),
                "same_side_overlap": sum(np.sign(act[k]) == np.sign(alt[k]) for k in top_a & top_c),
                "sensitive_shift_mean_bp": float((act - alt).mean() * 1e4),
                "top10_signed_realized_bp": _signed_realized_bp(act, y),
                "cf_top10_signed_realized_bp": _signed_realized_bp(alt, y),
                "reconstruction_max_abs_bp": gap,
            }
        )
        if n > I.REF[1]:
            book = _recommendation_vs_cf(recs, n, act, alt)
    pred_table = pd.DataFrame(rows)
    pred_table.to_csv(tables / "P1-3_half_day_predictions.csv", index=False)
    shown = feat[feat["sensitive"] | (feat["z_past_median"].abs() >= 1)].reset_index()
    md = [
        "## 3. Half session",
        f"sensitive columns ({len(sensitive)}): {', '.join(sensitive)}",
        md_table(I.fmt(shown)),
        "",
        md_table(I.fmt(pred_table.T.reset_index(), 1)),
    ]
    if book is not None:
        book.to_csv(tables / "P1-3_half_day_book.csv", index=False)
        md += ["", md_table(I.fmt(book, 4))]
    return md


def _weights(pred: pd.Series, recs: Path, n: pd.Timestamp) -> dict[str, float]:
    """The book the pilot's order rule makes of one session's predictions (indexed by (period,
    symbol)), at recommend.py's entry prices (recs/<n>_all.csv: the previous close)."""
    _, cfg = load_run(I.V29)
    px = pd.read_csv(recs / f"{n.date()}_all.csv").set_index("symbol")["open_px"]
    p = pred.droplevel("period")
    scores = pd.DataFrame({"symbol": p.index, "prediction": p.to_numpy()})
    scores["open_px"] = scores["symbol"].map(px)
    return target_weights(
        scores.dropna(subset=["open_px"]),
        trader=cfg.trader,
        costs=cfg.costs,
        capital=cfg.capital,
        hold_overnight=True,
    )


def _recommendation_vs_cf(recs: Path, n, act: pd.Series, alt: pd.Series) -> pd.DataFrame:
    """The recommended book of ``n`` (recs/<n>.csv), the order rule reproducing it from the
    reconstructed predictions, and the book the counterfactual predictions give."""
    rec = pd.read_csv(recs / f"{n.date()}.csv")
    w_act, w_alt = _weights(act, recs, n), _weights(alt, recs, n)
    names = list(dict.fromkeys([*rec["symbol"], *w_act, *w_alt]))
    out = pd.DataFrame({"symbol": names})
    out["weight_recommended"] = out["symbol"].map(rec.set_index("symbol")["weight"])
    out["weight_rule_reproduced"] = out["symbol"].map(w_act)
    out["weight_counterfactual"] = out["symbol"].map(w_alt)
    out["pred_bp"] = out["symbol"].map(act.droplevel("period") * 1e4)
    out["pred_bp_counterfactual"] = out["symbol"].map(alt.droplevel("period") * 1e4)
    return out.fillna(
        {"weight_recommended": 0.0, "weight_rule_reproduced": 0.0, "weight_counterfactual": 0.0}
    )


# ------------------------------------------------------------------------------- 4. nightly pull


def _runs(root: Path) -> dict[str, Path]:
    """The pilot's live runs that hold the November fold, by the session they predict."""
    found = sorted((root / "runs" / "live").glob("v29_2026-11-*"))
    return {p.name.removeprefix("v29_"): p for p in found if (p / "folds" / I.NOV_FOLD).exists()}


def _pair(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Two runs' predictions over the periods both have."""
    m = a.merge(b, on=["period", "symbol"], suffixes=("_a", "_b"))
    d = (m["prediction_b"] - m["prediction_a"]).abs()
    pa = m.set_index(["period", "symbol"])["prediction_a"]
    pb = m.set_index(["period", "symbol"])["prediction_b"]
    ta, tb = I.top_names(pa), I.top_names(pb)
    sets_a = pd.Series(ta.get_level_values("symbol"), index=ta.get_level_values("period"))
    sets_b = pd.Series(tb.get_level_values("symbol"), index=tb.get_level_values("period"))
    changed = [
        p
        for p in m["period"].unique()
        if set(sets_a.loc[[p]]) != set(sets_b.loc[[p]])
        or not np.array_equal(
            np.sign(pa.loc[p].loc[list(sets_a.loc[[p]])]),
            np.sign(pb.loc[p].loc[list(sets_a.loc[[p]])]),
        )
    ]
    return {
        "sessions": m["period"].nunique(),
        "rows": len(m),
        "rows_differing": int((d > TOL).sum()),
        "max_abs_diff_bp": d.max() * 1e4,
        "median_abs_diff_bp": d[d > TOL].median() * 1e4 if (d > TOL).any() else 0.0,
        "sessions_top10_changed": ", ".join(str(p.date()) for p in sorted(changed)),
    }


def _inputs_changed(run: Path, live: pd.DataFrame, recs: Path) -> tuple[pd.DataFrame, dict]:
    """The run's model applied to today's data_live inputs, against its saved predictions: the
    rows that differ are rows whose inputs changed since the run's evening. And what that does
    to the run's own recommendation (its last session): the book from the saved predictions
    against the book from today's inputs."""
    fold = run / "folds" / I.NOV_FOLD
    saved = fold_predictions(run, I.NOV_FOLD).set_index(["period", "symbol"])["prediction"]
    rows = live[live["period"].isin(saved.index.get_level_values("period").unique())]
    pred, _, _ = I.decompose(fold / "model", rows)
    pred = pred.reindex(saved.index)
    d = (pred - saved).abs()
    last = saved.index.get_level_values("period").max()
    out = d[d > TOL].rename("abs_diff").reset_index()
    out["where"] = np.where(
        out["period"] == last,
        "last session (the recommendation)",
        np.where(out["symbol"] == "SNDK", "SNDK", "other"),
    )
    table = out.groupby("where").agg(
        rows=("abs_diff", "size"),
        max_abs_diff_bp=("abs_diff", lambda s: s.max() * 1e4),
        largest=(
            "abs_diff",
            lambda s: "; ".join(
                f"{out.loc[i, 'symbol']} {out.loc[i, 'period'].date()}" for i in s.nlargest(3).index
            ),
        ),
    )
    on_last = saved.index.get_level_values("period") == last
    w_then, w_now = _weights(saved[on_last], recs, last), _weights(pred[on_last], recs, last)
    book = {
        "session": str(last.date()),
        "same_names_and_sides": {k: np.sign(v) for k, v in w_then.items()}
        == {k: np.sign(v) for k, v in w_now.items()},
        "max_abs_weight_change": max(
            abs(w_then.get(k, 0.0) - w_now.get(k, 0.0)) for k in {*w_then, *w_now}
        ),
    }
    return table, book


def _rescale_effect(ref: pd.DataFrame, live: pd.DataFrame) -> pd.DataFrame:
    """Per symbol whose features differ between the dataset and data_live on the rows both hold
    (Jun - Aug 2026, read from the dataset's own bars in both), the largest difference in the
    November model's units: only the symbols extend_data rescaled for a split should appear."""
    cols = I.fit_columns()
    lo, hi = pd.Timestamp("2026-06-01"), I.REF[1]
    a = ref[ref["period"].between(lo, hi)].set_index(["period", "symbol"])[cols]
    b = live[live["period"].between(lo, hi)].set_index(["period", "symbol"])[cols]
    a, b = a.align(b, join="inner")
    sd = a.std().replace(0.0, 1.0)
    diff = ((b - a).abs() / sd).where(~(a.isna() & b.isna()))
    per = diff.max(axis=1).groupby(level="symbol").max()
    nan_flip = (a.isna() != b.isna()).sum(axis=1).groupby(level="symbol").sum()
    out = pd.DataFrame({"max_abs_diff_sd": per, "nan_pattern_changes": nan_flip})
    return out[(out["max_abs_diff_sd"] > 0) | (out["nan_pattern_changes"] > 0)].reset_index()


def _added_dividends(data_live: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(data_live's dividends, the rows extend_data appended, those of them that repeat a
    (symbol, ex-date) the dataset already has). extend_data writes the dataset's rows first."""
    src = load_dividends(DATA)
    divs = load_dividends(data_live)
    added = divs.iloc[len(src) :]
    known = pd.MultiIndex.from_frame(src[["symbol", "ex_date"]])
    dup = added[pd.MultiIndex.from_frame(added[["symbol", "ex_date"]]).isin(known)]
    return divs, added, dup


def _val_panels(data_live: Path, divs: pd.DataFrame, dup: pd.DataFrame):
    """(panel, benchmark) of data_live as train.py scores a validation book: as it is, and without
    the dividends extend_data added twice."""
    _, cfg = load_run(I.V29)
    model = get_model(cfg.method)(**cfg.model)
    pool = model.symbol_pool(all_symbols(data_live))
    bars = load_bars(data_live, [*pool, BENCHMARK])
    out = {}
    for name, d in (("as is", divs), ("without the duplicates", divs.drop(dup.index))):
        panel = build_panel(
            bars[bars["symbol"].isin(pool)], SESSION_MINUTES, True, d[d["symbol"].isin(pool)]
        )
        bench = build_panel(
            bars[bars["symbol"] == BENCHMARK], SESSION_MINUTES, True, d[d["symbol"] == BENCHMARK]
        )
        out[name] = (panel, bench.set_index("session")["y"])
    return out


def _dividends(divs: pd.DataFrame, added: pd.DataFrame, dup: pd.DataFrame) -> dict:
    end = load_dividends(DATA)["ex_date"].max()
    old = added[added["ex_date"] <= end]
    return {
        "added_rows": len(added),
        "added_ex_dates": f"{added['ex_date'].min().date()} .. {added['ex_date'].max().date()}",
        "added_with_ex_date_on_or_before_dataset_end": len(old),
        "added_repeating_a_dataset_symbol_and_ex_date": len(dup),
        "repeated_ex_date_range": f"{dup['ex_date'].min().date()} .. {dup['ex_date'].max().date()}",
        "repeated_div_ret_median_bp": float(dup["div_ret"].median() * 1e4),
        "repeated_by_month": dup["ex_date"]
        .dt.strftime("%Y-%m")
        .value_counts()
        .sort_index()
        .to_dict(),
        "latest_ex_date": str(divs["ex_date"].max().date()),
    }


def _extend_logs(root: Path) -> pd.DataFrame:
    rows = []
    for p in sorted((root / "results" / "field_eval" / "logs").glob("extend*.log")):
        text = p.read_text()
        resc = re.search(r"^rescaled: (.*)$", text, re.M)
        divs = re.search(r"^dividends added: (\d+)$", text, re.M)
        added = re.search(r"^added rows per symbol: median (\d+)", text, re.M)
        rows.append(
            {
                "log": p.name,
                "rescaled": resc.group(1) if resc else "",
                "added_rows_median": int(added.group(1)) if added else None,
                "dividends_added": int(divs.group(1)) if divs else None,
            }
        )
    return pd.DataFrame(rows)


def nightly(root: Path, data_live: Path, ref, live: pd.DataFrame, tables: Path) -> list[str]:
    runs = _runs(root)
    dates = list(runs)
    preds = {d: fold_predictions(r, I.NOV_FOLD) for d, r in runs.items()}
    pairs = [(a, b) for i, a in enumerate(dates) for b in dates[i + 1 :]]
    test = pd.DataFrame([{"run_a": a, "run_b": b, **_pair(preds[a], preds[b])} for a, b in pairs])
    test.to_csv(tables / "P1-3_nightly_test_predictions.csv", index=False)

    recs = root / "results" / "field_eval" / "recs"
    found = {d: _inputs_changed(r, live, recs) for d, r in runs.items()}
    changed = pd.concat({d: t for d, (t, _) in found.items()}, names=["run"]).reset_index()
    changed.to_csv(tables / "P1-3_nightly_inputs_changed.csv", index=False)
    rec_books = pd.DataFrame([{"run": d, **b} for d, (_, b) in found.items()])
    rescale = _rescale_effect(ref, live)
    rescale.to_csv(tables / "P1-3_rescale_effect.csv", index=False)

    divs, added, dup = _added_dividends(data_live)
    panels = _val_panels(data_live, divs, dup)
    _, cfg = load_run(I.V29)
    val, vrows = {}, []
    for d, r in runs.items():
        fold = r / "folds" / I.NOV_FOLD
        val[d] = pd.read_parquet(fold / "val" / "predictions.parquet")
        row = {"run": d, "recorded_val_net_sharpe": recorded_val_sharpe(r, I.NOV_FOLD)}
        window = fold_meta(r, I.NOV_FOLD)["val"]
        for name, (panel, bench) in panels.items():
            periods = window_periods(panel, window, skip_sessions=cfg.folds.embargo_days)
            metrics = score_book(
                val[d][["period", "symbol", "prediction"]], panel, periods, cfg, bench
            )[3]
            row[f"rescored_today_{name.replace(' ', '_')}"] = val_net_sharpe(metrics)
        art = LinearArtifact.load(fold / "model")
        first = LinearArtifact.load(runs[dates[0]] / "folds" / I.NOV_FOLD / "model")
        row["max_abs_coef_diff_vs_first"] = float(np.abs(art.coef - first.coef).max())
        row["max_abs_coef"] = float(np.abs(art.coef).max())
        vrows.append(row)
    val_table = pd.DataFrame(vrows)
    vdiff = []
    for a, b in pairs:
        m = val[a].merge(val[b], on=["period", "symbol"], suffixes=("_a", "_b"))
        for col in ("prediction", "y", "label"):
            dd = (m[f"{col}_b"] - m[f"{col}_a"]).abs()
            hit = m.assign(diff=dd)[dd > TOL]
            vdiff.append(
                {
                    "run_a": a,
                    "run_b": b,
                    "column": col,
                    "rows": len(m),
                    "rows_differing": len(hit),
                    "max_abs_diff": dd.max(),
                    "first_period_differing": hit["period"].min(),
                    "largest": "; ".join(
                        f"{r.symbol} {r.period.date()} {getattr(r, col + '_a'):.6f}"
                        f"->{getattr(r, col + '_b'):.6f}"
                        for r in hit.nlargest(3, "diff").itertuples()
                    ),
                }
            )
    vdiff = pd.DataFrame(vdiff)
    val_table.to_csv(tables / "P1-3_nightly_validation.csv", index=False)
    vdiff.to_csv(tables / "P1-3_nightly_validation_rows.csv", index=False)
    div_facts = _dividends(divs, added, dup)
    logs = _extend_logs(root)
    dup.to_csv(tables / "P1-3_duplicated_dividends.csv", index=False)
    return [
        "## 4. Nightly data changes",
        md_table(I.fmt(test, 3)),
        "",
        md_table(I.fmt(changed, 3)),
        "",
        md_table(I.fmt(rec_books, 4)),
        "",
        md_table(I.fmt(rescale, 6)),
        "",
        md_table(I.fmt(val_table, 6)),
        "",
        md_table(I.fmt(vdiff, 8)),
        "",
        json.dumps(div_facts),
        "",
        md_table(logs),
    ]
