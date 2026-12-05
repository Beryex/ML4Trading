"""R1: the pilot's dividend fix (scripts/field_eval/extend_data.py, ``select_dividends``) applied
offline to the dividends a pull already appended, and what it changes in the live folds.

    ML4T_PILOT_REPO=<the pilot's folder> .venv/bin/python scripts/final/r1_dividends.py \
        --data-live runs/final/r1/data_live_2026-11-30 [--refit-root runs/final/r1/refit_fixed \
        --pred-dirs runs/final/r1/refit_asis/data_pred runs/final/r1/refit_fixed/data_pred]

Reads, never writes: data/, ``--data-live`` (an APFS clone of the pilot's data_live), and the
pilot's runs/live/ and results/field_eval/recs/. Writes ``<data-live>_fixed`` (a clone of
``--data-live`` whose dividends.parquet is corrected, its manifest entry updated) and
results/final/tables/R1_*.csv.

1. Selection: the rows extend_data appended (data_live's dividends after the dataset's own,
   which come first and unchanged) through ``select_dividends`` (ex-date after the dataset's last
   session, no later than the pull's end, (symbol, ex-date) not in the dataset), rows of one
   (symbol, ex-date) summed as ``dividend_rows`` does.
2. Labels: ``build_panel`` on the clone's bars with the dividends as they are and corrected; the
   (symbol, session) labels y, and the fit's target y / sigma, that change inside the November
   fold's validation window and the December fold's deploy-fit window, over v29's pool (every fit
   uses it) and the names each window trades (validation account; deploy universe).
3. Validation accounts rescored on both dividend sets, as train.py scores them: the November
   fold's (the 27 and 30 Nov runs' saved predictions) and the December fold's (the 1 Dec run's).
4. With ``--refit-root`` (where recommend.py, unmodified, ran on ``<data-live>_fixed``): the
   December fold's validation net Sharpe, predictions and coefficients against the pilot's 1 Dec
   run, its 1 Dec book against the recommendation sent, and (if fitted there as
   runs/live/nov_fold_corrected) the November fold against the pilot's 30 Nov run.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    DATA,
    ROOT,
    TABLES,
    fold_meta,
    load_run,
    md_table,
    recorded_val_sharpe,
    val_net_sharpe,
)

from ml4trading.config import BENCHMARK, SESSION_MINUTES
from ml4trading.data import all_symbols, load_bars, load_dividends
from ml4trading.models import get_model
from ml4trading.models.learned.linear import LinearArtifact
from ml4trading.models.learned.risk_adjust import trailing_volatility
from ml4trading.periods import build_panel
from ml4trading.pipeline import score_book, window_periods

PILOT = Path(os.environ.get("ML4T_PILOT_REPO", ROOT))
V29 = "v29"
#: (run, fold) of the live folds checked, and the label windows: the November fold's validation
#: window and the December fold's deploy fit (its fit_end).
NOV = ("v29_2026-11-27", "F2026-11")
NOV_30 = ("v29_2026-11-30", "F2026-11")
DEC = ("v29_2026-12-01", "F2026-12")
WINDOWS = {
    "Nov fold validation": (NOV, "2025-11-01", "2026-10-31"),
    "Dec fold deploy fit": (DEC, "2023-12-01", "2026-11-20"),
}
TOL = 1e-12


def _extend_data():
    path = ROOT / "scripts" / "field_eval" / "extend_data.py"
    spec = importlib.util.spec_from_file_location("field_eval_extend_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dataset_last_session() -> pd.Timestamp:
    """The dataset's last session, as extend_data takes it: the latest bar date of any symbol."""
    last = max(
        pd.read_parquet(p, columns=["ts"])["ts"].max()
        for p in (DATA / "bars_30min").glob("*.parquet")
    )
    return last.tz_localize(None).normalize()


def corrected(data_live: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict, pd.DataFrame]:
    """(data_live's dividends, the corrected ones, the selection's counts, the dropped rows)."""
    ext = _extend_data()
    src = load_dividends(DATA)
    live = load_dividends(data_live)
    head = live.iloc[: len(src)].reset_index(drop=True)
    assert head.equals(src), "data_live's dividends do not start with the dataset's"
    added = live.iloc[len(src) :]
    manifest = json.loads((data_live / "MANIFEST.json").read_text())
    after = dataset_last_session()
    until = pd.Timestamp(manifest["live_extension"]["end"])
    kept, counts = ext.select_dividends(added, src, after, until)
    summed = kept.groupby(["symbol", "ex_date"], as_index=False, sort=True)["div_ret"].sum()
    summed["ex_date"] = summed["ex_date"].astype(src["ex_date"].dtype)
    fixed = pd.concat([src, summed], ignore_index=True)
    pairs = pd.MultiIndex.from_frame(added[["symbol", "ex_date"]])
    held = pd.MultiIndex.from_frame(src[["symbol", "ex_date"]])
    keep_pairs = pd.MultiIndex.from_frame(kept[["symbol", "ex_date"]])
    dropped = added[~pairs.isin(keep_pairs)].assign(
        in_dataset=pairs[~pairs.isin(keep_pairs)].isin(held)
    )
    fixed_added = fixed.iloc[len(src) :]
    counts.update(
        dataset_last_session=str(after.date()),
        pull_end=str(until.date()),
        appended_rows_before=len(added),
        appended_repeating_a_dataset_pair_before=int(pairs.isin(held).sum()),
        appended_rows_after=len(fixed_added),
        appended_repeating_a_dataset_pair_after=int(
            pd.MultiIndex.from_frame(fixed_added[["symbol", "ex_date"]]).isin(held).sum()
        ),
        same_day_rows_summed=len(kept) - len(summed),
        appended_ex_dates_after=f"{fixed_added['ex_date'].min().date()} .. "
        f"{fixed_added['ex_date'].max().date()}",
    )
    return live, fixed, counts, dropped


def write_fixed(data_live: Path, fixed: pd.DataFrame) -> Path:
    """``<data_live>_fixed``: an APFS clone of ``data_live`` with the corrected dividends."""
    out = data_live.with_name(data_live.name + "_fixed")
    if out.exists():
        subprocess.run(["rm", "-rf", str(out)], check=True)
    subprocess.run(["cp", "-cR", str(data_live), str(out)], check=True)
    fixed.to_parquet(out / "dividends.parquet", index=False)
    ext = _extend_data()
    manifest = json.loads((out / "MANIFEST.json").read_text())
    manifest["files"]["dividends.parquet"] = {
        "rows": len(fixed),
        "sha256": ext.sha256(out / "dividends.parquet"),
    }
    manifest["live_extension"]["dividends_added"] = len(fixed) - len(load_dividends(DATA))
    manifest["live_extension"]["r1_offline_fix"] = "select_dividends on the appended rows"
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return out


def panels(data_live: Path, divs: dict[str, pd.DataFrame]):
    """Per dividend set: (v29's pool panel, the benchmark's y by session), as train.py builds
    them from ``data_live``'s bars."""
    _, cfg = load_run(V29)
    pool = get_model(cfg.method)(**cfg.model).symbol_pool(all_symbols(data_live))
    bars = load_bars(data_live, [*pool, BENCHMARK])
    out = {}
    for name, d in divs.items():
        panel = build_panel(
            bars[bars["symbol"].isin(pool)], SESSION_MINUTES, True, d[d["symbol"].isin(pool)]
        )
        bench = build_panel(
            bars[bars["symbol"] == BENCHMARK], SESSION_MINUTES, True, d[d["symbol"] == BENCHMARK]
        )
        out[name] = (panel, bench.set_index("session")["y"])
    return out, pool


def _names(run: str, fold: str, which: str) -> set[str]:
    """A live fold's names: its validation account's (the symbols of its saved validation
    predictions) or its deploy universe (universe.json, what the month trades)."""
    fdir = PILOT / "runs" / "live" / run / "folds" / fold
    if which == "validation":
        return set(
            pd.read_parquet(fdir / "val" / "predictions.parquet", columns=["symbol"])["symbol"]
        )
    return set(json.loads((fdir / "universe.json").read_text()))


def label_changes(p: dict, pool: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per window and names (v29's pool, which every fit uses; the names the window trades):
    the realized-return labels y that change, and the fit's target y / sigma that changes with
    them (``risk_adjust: vol``: sigma is the symbol's trailing std of y over ``vol_window`` rows,
    so one changed y moves the next ``vol_window`` targets of its symbol)."""
    _, cfg = load_run(V29)
    window = cfg.model["vol_window"]
    y, target = {}, {}
    for name, (panel, _) in p.items():
        idx = pd.MultiIndex.from_frame(panel[["symbol", "session"]])
        y[name] = pd.Series(panel["y"].to_numpy(), index=idx)
        target[name] = y[name] / trailing_volatility(panel, window)
    measures = {"y": (y["corrected"] - y["as is"]).dropna()}
    measures["y / sigma"] = (target["corrected"] - target["as is"]).dropna()
    rows, changed = [], []
    for wname, ((run, fold), lo, hi) in WINDOWS.items():
        which = "validation" if "validation" in wname else "deploy"
        traded = (f"{fold} {which} names", _names(run, fold, which))
        for label, d in measures.items():
            ses = d.index.get_level_values("session")
            inside = d[(ses >= pd.Timestamp(lo)) & (ses <= pd.Timestamp(hi))]
            for names, keep in (("v29 pool", set(pool)), traded):
                x = inside[inside.index.get_level_values("symbol").isin(keep)]
                hit = x[x.abs() > TOL]
                scale = 1e4 if label == "y" else 1.0
                rows.append(
                    {
                        "window": f"{wname} {lo}..{hi}",
                        "label": label,
                        "names": f"{names} ({len(keep)})",
                        "rows": len(x),
                        "changed": len(hit),
                        "symbols": hit.index.get_level_values("symbol").nunique(),
                        "lowered": int((hit < 0).sum()),
                        "raised": int((hit > 0).sum()),
                        "median_abs_change": float(hit.abs().median() * scale) if len(hit) else 0.0,
                        "max_abs_change": float(hit.abs().max() * scale) if len(hit) else 0.0,
                        "unit": "bp" if label == "y" else "target units",
                    }
                )
                if label == "y" and names != "v29 pool":
                    changed.append(hit.rename("y_change").reset_index().assign(window=wname))
    return pd.DataFrame(rows), pd.concat(changed, ignore_index=True)


def rescore(p: dict, p_pred: dict | None = None) -> pd.DataFrame:
    """Each live fold's saved validation predictions scored on both dividend sets; with
    ``p_pred`` (the same panels built from recommend.py's data_pred, with its placeholder bar on
    the next session) the December fold's also on those, as its run scored it: the placeholder
    gives the data's last session an exit, so its validation window has one more period."""
    _, cfg = load_run(V29)
    rows = []
    for run, fold in (NOV, NOV_30, DEC):
        rdir = PILOT / "runs" / "live" / run
        val = pd.read_parquet(rdir / "folds" / fold / "val" / "predictions.parquet")
        row = {"run": run, "fold": fold, "recorded": recorded_val_sharpe(rdir, fold)}
        window = fold_meta(rdir, fold)["val"]
        sets = {"": p, "_with_placeholder": p_pred if (run, fold) == DEC and p_pred else {}}
        for tag, panels_ in sets.items():
            for name, (panel, bench) in panels_.items():
                periods = window_periods(panel, window, skip_sessions=cfg.folds.embargo_days)
                book = val[["period", "symbol", "prediction"]]
                m = score_book(book, panel, periods, cfg, bench)[3]
                row[f"rescored_{name.replace(' ', '_')}{tag}"] = val_net_sharpe(m)
                row[f"periods{tag}"] = len(periods)
        rows.append(row)
    return pd.DataFrame(rows)


def compare_fold(live: Path, refit: Path, fold: str) -> dict:
    """A live run's fold against the same fold refitted on the corrected data: validation net
    Sharpe, predictions (test month and validation), validation labels, coefficients."""
    facts = {
        "val_net_sharpe_live": recorded_val_sharpe(live, fold),
        "val_net_sharpe_refit": recorded_val_sharpe(refit, fold),
        "fit_end_live": fold_meta(live, fold)["fit_end"],
        "fit_end_refit": fold_meta(refit, fold)["fit_end"],
    }
    for f, tag in (
        ("predictions.parquet", "test month"),
        ("val/predictions.parquet", "validation"),
    ):
        a = pd.read_parquet(live / "folds" / fold / f)
        b = pd.read_parquet(refit / "folds" / fold / f)
        m = a.merge(b, on=["period", "symbol"], suffixes=("_live", "_refit"))
        dp = (m["prediction_refit"] - m["prediction_live"]).abs()
        facts[f"{tag}_rows"] = len(m)
        facts[f"{tag}_predictions_differing"] = int((dp > TOL).sum())
        facts[f"{tag}_max_abs_prediction_change_bp"] = float(dp.max() * 1e4)
        for col in ("y", "label"):
            if f"{col}_live" in m:
                d = (m[f"{col}_refit"] - m[f"{col}_live"]).abs()
                facts[f"{tag}_{col}_differing"] = int((d > TOL).sum())
    a, b = (LinearArtifact.load(d / "folds" / fold / "model") for d in (live, refit))
    facts["max_abs_coef_change"] = float(np.abs(b.coef - a.coef).max())
    facts["max_abs_coef"] = float(np.abs(a.coef).max())
    return facts


def compare_book(refit_root: Path) -> tuple[pd.DataFrame, dict]:
    """The 1 Dec book recommend.py made on the corrected data (under ``refit_root``) against the
    recommendation sent (the pilot's recs/2026-12-01.csv)."""
    cols = ["symbol", "side", "weight", "shares", "pred_return_bp"]
    rec = pd.read_csv(PILOT / "results/field_eval/recs/2026-12-01.csv")
    new = pd.read_csv(refit_root / "results/field_eval/recs/2026-12-01.csv")
    book = rec[cols].merge(new[cols], on="symbol", how="outer", suffixes=("_sent", "_refit"))
    facts = {
        "same_names_and_sides": set(zip(rec["symbol"], rec["side"], strict=True))
        == set(zip(new["symbol"], new["side"], strict=True)),
        "max_abs_weight_change": float((book["weight_refit"] - book["weight_sent"]).abs().max()),
        "shares_changed": int((book["shares_refit"] != book["shares_sent"]).sum()),
        "max_abs_pred_return_change_bp": float(
            (book["pred_return_bp_refit"] - book["pred_return_bp_sent"]).abs().max()
        ),
    }
    return book, facts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-live", type=Path, required=True)
    ap.add_argument(
        "--refit-root",
        type=Path,
        default=None,
        help="where recommend.py ran on <data-live>_fixed: runs/live/v29_2026-12-01, "
        "results/field_eval/recs/ and (optional) runs/live/nov_fold_corrected",
    )
    ap.add_argument(
        "--pred-dirs",
        type=Path,
        nargs=2,
        default=None,
        metavar=("AS_IS", "CORRECTED"),
        help="recommend.py's data_pred of the as-is and the corrected refit",
    )
    args = ap.parse_args()
    TABLES.mkdir(parents=True, exist_ok=True)
    live, fixed, counts, dropped = corrected(args.data_live)
    print("selection:", json.dumps(counts, indent=1, default=str))
    dropped.to_csv(TABLES / "R1_dropped_dividends.csv", index=False)
    print("dropped, not in the dataset:\n", dropped[~dropped["in_dataset"]].to_string())
    print(
        "dropped by month:",
        dropped["ex_date"].dt.strftime("%Y-%m").value_counts().sort_index().to_dict(),
    )
    out = write_fixed(args.data_live, fixed)
    print("corrected clone:", out)
    p, pool = panels(args.data_live, {"as is": live, "corrected": fixed})
    labels, changed = label_changes(p, pool)
    labels.to_csv(TABLES / "R1_label_changes.csv", index=False)
    changed.to_csv(TABLES / "R1_changed_labels.csv", index=False)
    print(md_table(labels))
    p_pred = None
    if args.pred_dirs:
        a, c = args.pred_dirs
        p_pred = {
            "as is": panels(a, {"as is": live})[0]["as is"],
            "corrected": panels(c, {"corrected": fixed})[0]["corrected"],
        }
    val = rescore(p, p_pred)
    val.to_csv(TABLES / "R1_validation_rescored.csv", index=False)
    print(md_table(val))
    if args.refit_root is not None:
        root = args.refit_root.resolve()
        runs = {
            DEC[1]: (PILOT / "runs/live" / DEC[0], root / "runs/live" / DEC[0]),
            NOV[1]: (PILOT / "runs/live" / NOV_30[0], root / "runs/live/nov_fold_corrected"),
        }
        facts = {
            f"{fold} ({live.name} vs refit)": compare_fold(live, refit, fold)
            for fold, (live, refit) in runs.items()
            if (refit / "folds" / fold).exists()
        }
        book, book_facts = compare_book(root)
        table = pd.DataFrame(facts)
        table.index.name = "quantity"
        table.reset_index().to_csv(TABLES / "R1_refit_facts.csv", index=False)
        book.to_csv(TABLES / "R1_refit_book.csv", index=False)
        print(md_table(table.reset_index()))
        print(json.dumps(book_facts))
        print(md_table(book))


if __name__ == "__main__":
    main()
