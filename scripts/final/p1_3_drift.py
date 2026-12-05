"""P1-3: live-data drift of Linear (developed) (v29) as the field pilot runs it.

    .venv/bin/python scripts/final/p1_3_drift.py [--pilot-root <the pilot's clone>]
        [--data-live <pilot-root>/data_live] [--nov-run v29_2026-11-30]

The pilot root (default $ML4T_PILOT_REPO, else this repository) holds data_live/ (the dataset plus
Alpaca's bars, as scripts/field_eval/extend_data.py writes it), runs/live/v29_<D>/ (recommend.py's
November-fold runs) and results/field_eval/{recs,logs}/.

1. Feature and prediction drift. Reference: the backtest data, periods 1 Sep 2025 .. 31 Aug 2026;
   live: data_live, periods 1 Sep 2026 .. its next session (data_live holds the dataset's own bars
   up to 31 Aug, the overlap week included, and Alpaca's after it). Names: the pilot's November
   fold universe (100), the same in both windows. For each of the 181 fit columns and for the
   daily top-10 median |prediction|: PSI (10 bins at the reference deciles, empty bins floored at
   ``EPS``) and the two-sample KS statistic with two p-values, rows as if independent and
   sessions as the sample size. Reference predictions: v29's saved test predictions; live: the
   live folds F2026-09 and F2026-10 (``p1_3_inputs.live_folds``) and the pilot's November run.
2. The live sessions whose top-10 median exceeds the reference year's maximum (all in November):
   each day's top-10 names' predictions decomposed per feature (November model), each input
   against its reference distribution; the universe's median 1-day return on the day's row and
   VOO's and QQQ's return on the session it reads; and the raw bars of the day's names, VOO and
   QQQ checked over the ``BAR_SESSIONS`` sessions up to and including the day.
3. and 4. are ``p1_3_checks``: the 27 Nov half session, and what the nightly data pull changes.

Reads, never writes: data/, <data-live>, <pilot-root>/runs/live/ and
<pilot-root>/results/field_eval/{recs,logs}/. Builds (git-ignored, reused): runs/final/drift/.
Writes results/final/tables/P1-3_*.csv, figures/P1-3_daily_top10.png and
runs/final/drift/P1-3_tables.md (the section's tables in Markdown). At most 4 feature-build
processes (``ML4T_WORKERS``, as recommend.py). About 4 minutes from scratch (three frame builds
and the two live folds), 15 s once runs/final/drift/ holds them.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import p1_3_inputs as I
import pandas as pd
from common import (
    DATA,
    LINEAR,
    fold_meta,
    fold_predictions,
    folds_of,
    md_table,
    out_dir,
    recorded_val_sharpe,
    test_predictions,
)
from p1_3_checks import half_day, nightly
from plotstyle import COLOR, GRID, TEXT_2, figure, save
from scipy.stats import ks_2samp, kstwobign

from ml4trading.config import TIMEZONE
from ml4trading.models.learned.linear import LinearArtifact, impute_by_period
from ml4trading.periods import nyse_sessions

#: Proportion floor of an empty PSI bin (either window).
EPS = 1e-4
BINS = 10
#: The two peak days the figure marks: the first market-wide one and the live maximum.
EVENT = pd.Timestamp("2026-11-06")
LIVE_MAX = pd.Timestamp("2026-11-24")
#: The bar checks of a peak day cover it and the sessions before it, this many in all (the
#: session its row reads among them).
BAR_SESSIONS = 5
#: The bar checks' anomaly counts, summed per peak day.
ANOMALIES = (
    "duplicated_ts",
    "off_grid_bars",
    "ohlc_inconsistent",
    "zero_volume_bars",
    "reversed_next_bar",
    "dividend_ex_date",
)
#: The placebo: the same PSI within the backtest data, Sep 2025 - May 2026 against Jun - Aug 2026.
PLACEBO_SPLIT = pd.Timestamp("2026-06-01")
#: A regular session's 30-minute bar starts, 09:30 .. 15:30.
BAR_STARTS = {f"{h:02d}:{m:02d}" for h in range(9, 16) for m in (0, 30)} - {"09:00"}

FAMILIES = (
    ("session length", r"^(Hour_Index|Time_Portion)"),
    (
        "slow (literature)",
        r"^(mom_|high_52w|max_21|beta_252|ivol_63|resid_mom|amihud_21|rskew_21|overnight_21"
        r"|intraday_21|volatility_252)",
    ),
    ("cross-sectional rank", r"^(Rank_|Relative_Return_Rank)"),
    ("volume and flow", r"(Volume|OBV|Flow|CMF|MFI|Vol_Down|Vol_Up)"),
    (
        "volatility and range",
        r"(Volatility|Range|Bollinger|Vol_Ratio|Return_abs|High_Low|Shadow|_std$)",
    ),
    ("return, trend and oscillator", r"."),
)


def family(feature: str) -> str:
    return next(name for name, pattern in FAMILIES if re.search(pattern, feature))


def psi(ref: np.ndarray, live: np.ndarray) -> float:
    """PSI of ``live`` against ``ref`` (finite values): bins (q_k-1, q_k] at the reference deciles
    (repeated edges merged), each proportion floored at ``EPS``."""
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, BINS + 1)[1:-1]))
    r = np.bincount(np.searchsorted(edges, ref), minlength=len(edges) + 1) / len(ref)
    v = np.bincount(np.searchsorted(edges, live), minlength=len(edges) + 1) / len(live)
    r, v = np.maximum(r, EPS), np.maximum(v, EPS)
    return float(np.sum((v - r) * np.log(v / r)))


def ks(ref: np.ndarray, live: np.ndarray, n_ref: int, n_live: int) -> tuple[float, float, float]:
    """(KS statistic, its p-value over the rows, its asymptotic p-value with ``n_ref`` and
    ``n_live`` -- the sessions -- as the sample sizes)."""
    res = ks_2samp(ref, live)
    en = n_ref * n_live / (n_ref + n_live)
    return float(res.statistic), float(res.pvalue), float(kstwobign.sf(res.statistic * np.sqrt(en)))


def finite(x: pd.Series) -> np.ndarray:
    v = x.to_numpy(dtype=float)
    return v[np.isfinite(v)]


def feature_drift(ref: pd.DataFrame, live: pd.DataFrame, model_dir: Path, m_live: float):
    """One row per fit column: PSI, KS, missing shares, the within-backtest placebo PSI, and the
    shift of the column's mean in the November model's units with what it moves a prediction."""
    art = LinearArtifact.load(model_dir)
    coef = pd.Series(art.coef, index=art.feature_names())
    n_ref, n_live = ref["period"].nunique(), live["period"].nunique()
    early, late = ref[ref["period"] < PLACEBO_SPLIT], ref[ref["period"] >= PLACEBO_SPLIT]
    rows = []
    for c in I.fit_columns():
        r, v = finite(ref[c]), finite(live[c])
        d, p_rows, p_sessions = ks(r, v, n_ref, n_live)
        shift = (v.mean() - r.mean()) / art.std[c]
        rows.append(
            {
                "feature": c,
                "family": family(c),
                "psi": psi(r, v),
                "ks": d,
                "ks_p_rows": p_rows,
                "ks_p_sessions": p_sessions,
                "psi_placebo": psi(finite(early[c]), finite(late[c])),
                "missing_ref": ref[c].isna().mean(),
                "missing_live": live[c].isna().mean(),
                "median_ref": np.median(r),
                "median_live": np.median(v),
                "mean_shift_model_sd": shift,
                "coef": coef[c],
                "pred_shift_bp": coef[c] * shift * m_live * 1e4,
            }
        )
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)


def multiplier(frames: pd.DataFrame) -> pd.Series:
    """Per period: m_t, the median sigma over the pool rows (``risk_adjust: vol``)."""
    return frames.groupby("period")["sigma"].median()


def prediction_drift(ref_preds, live_preds, m_ref, m_live):
    """(daily table, summary table) of the daily top-10 median |prediction| in both windows, with
    m_t and the top-10 median |z| = |prediction| / m_t (the model's own output)."""
    daily = []
    for window, preds, m in (("reference", ref_preds, m_ref), ("live", live_preds, m_live)):
        t = I.top_median(preds)
        daily.append(
            pd.DataFrame(
                {
                    "period": t.index,
                    "window": window,
                    "top10_median_bp": t.to_numpy() * 1e4,
                    "m_t_bp": m.reindex(t.index).to_numpy() * 1e4,
                }
            )
        )
    daily = pd.concat(daily, ignore_index=True)
    daily["top10_median_z"] = daily["top10_median_bp"] / daily["m_t_bp"]
    ref, live = (daily[daily["window"] == w] for w in ("reference", "live"))
    rows = []
    for col in ("top10_median_bp", "m_t_bp", "top10_median_z"):
        r, v = ref[col].to_numpy(), live[col].to_numpy()
        d, _, p = ks(r, v, len(r), len(v))
        rows.append(
            {
                "quantity": col,
                "sessions_ref": len(r),
                "sessions_live": len(v),
                "median_ref": np.median(r),
                "median_live": np.median(v),
                "p90_ref": np.quantile(r, 0.9),
                "p90_live": np.quantile(v, 0.9),
                "max_ref": r.max(),
                "max_live": v.max(),
                "psi": psi(r, v),
                "ks": d,
                "ks_p": p,
            }
        )
    return daily, pd.DataFrame(rows)


def percentile(ref: pd.DataFrame, feature: str, x: float) -> float:
    """The share of the reference rows at or below ``x``, in percent."""
    r = finite(ref[feature])
    return float((r <= x).mean() * 100) if np.isfinite(x) else np.nan


def peak_drivers(live, ref_u, nov_run: Path, universe, days: list[pd.Timestamp]):
    """(names, features, reconstruction gap in bp) of the November ``days``. Names: each top-10
    name's five largest contributions in the direction of its prediction, each input against the
    reference rows of the universe. Features: per feature, the mean signed contribution over the
    day's top 10 against the other November sessions' median."""
    rows = live[live["period"].dt.month.eq(11) & live["period"].dt.year.eq(2026)]
    if not set(days) <= set(rows["period"]):
        raise ValueError(f"a peak day outside the November fold: {[str(d.date()) for d in days]}")
    model_dir = nov_run / "folds" / I.NOV_FOLD / "model"
    pred, contrib, m = I.decompose(model_dir, rows)
    art = LinearArtifact.load(model_dir)
    saved = fold_predictions(nov_run, I.NOV_FOLD).set_index(["period", "symbol"])
    gap = float((pred.reindex(saved.index) - saved["prediction"]).abs().max() * 1e4)
    top = I.top_names(pred[pred.index.get_level_values("symbol").isin(universe)])
    signed = contrib.loc[top].mul(np.sign(pred.loc[top]), axis=0)
    by_day = signed.groupby(level="period").mean() * 1e4
    feats, names = [], []
    for day in days:
        f = pd.DataFrame(
            {
                "day": day.date(),
                "feature": by_day.columns,
                "family": [family(c) for c in by_day.columns],
                "contrib_bp": by_day.loc[day].to_numpy(),
                "contrib_bp_other_nov_median": by_day.drop(day).median().to_numpy(),
            }
        )
        feats.append(f.sort_values("contrib_bp", ascending=False))
        x = rows[rows["period"] == day].set_index("symbol")
        z = impute_by_period(x.set_index("period", append=True)[art.feature_names()]) - art.mean
        z = (z / art.std).droplevel("period")
        for period, sym in top[top.get_level_values("period") == day]:
            s = np.sign(pred[(period, sym)])
            c = signed.loc[(period, sym)].sort_values(ascending=False) * 1e4
            for rank, (feature, bp) in enumerate(c.head(5).items(), 1):
                names.append(
                    {
                        "day": day.date(),
                        "symbol": sym,
                        "prediction_bp": pred[(period, sym)] * 1e4,
                        "realized_bp": x.loc[sym, "y"] * 1e4,
                        "m_t_bp": m[(period, sym)] * 1e4,
                        "rank": rank,
                        "feature": feature,
                        "value": x.loc[sym, feature],
                        "ref_percentile": percentile(ref_u, feature, x.loc[sym, feature]),
                        "model_z": z.loc[sym, feature],
                        "contrib_bp": bp * s,
                        "share_of_prediction": bp / abs(pred[(period, sym)] * 1e4),
                    }
                )
    return pd.DataFrame(names), pd.concat(feats, ignore_index=True), gap


def _features_text(f: pd.DataFrame) -> str:
    return "; ".join(
        f"{r.feature} {r.contrib_bp:+.0f} ({r.contrib_bp_other_nov_median:+.0f})"
        for r in f.itertuples()
    )


def peak_days(days, daily, live_u, names, feats, bars) -> pd.DataFrame:
    """One row per peak day: its top-10 median, m_t and |z|, the top 10's sides, 1-day returns
    and realized return; the universe's median 1-day return and share down on the day's row;
    VOO's and QQQ's return and opening gap on the session the row reads; the three largest
    contributions in the direction of the predictions and the three largest against it (bp; in
    brackets the other November days' median); and the bar checks' anomalies over the day's
    window."""
    d = daily.set_index("period")
    sessions = nyse_sessions()
    rows = []
    for day in days:
        n = names[names["day"] == day.date()].drop_duplicates("symbol").set_index("symbol")
        u = live_u[live_u["period"] == day].set_index("symbol")
        f = feats[feats["day"] == day.date()]
        b = bars[bars["day"] == day.date()]
        read = sessions[sessions < day][-1]
        on_read = b[b["session"] == read.date()].set_index("symbol")
        r1 = u.loc[n.index, "Return_1d"] * 100
        row = {
            "day": day.date(),
            "reads_session": read.date(),
            "top10_median_bp": d.loc[day, "top10_median_bp"],
            "m_t_bp": d.loc[day, "m_t_bp"],
            "top10_median_z": d.loc[day, "top10_median_z"],
            "longs": int((n["prediction_bp"] > 0).sum()),
            "shorts": int((n["prediction_bp"] < 0).sum()),
            "top10": ", ".join(n.index),
            "top10_return_1d_pct_min": r1.min(),
            "top10_return_1d_pct_max": r1.max(),
            "universe_median_return_1d_pct": u["Return_1d"].median() * 100,
            "universe_share_down": (u["Return_1d"] < 0).mean(),
        }
        for sym in ("VOO", "QQQ"):
            row[f"{sym.lower()}_return_pct"] = on_read.loc[sym, "return_pct"]
            row[f"{sym.lower()}_gap_pct"] = on_read.loc[sym, "gap_pct"]
        row["top10_signed_realized_bp"] = (np.sign(n["prediction_bp"]) * n["realized_bp"]).mean()
        row["drivers"] = _features_text(f.head(3))
        row["offsets"] = _features_text(f.tail(3).iloc[::-1])
        row["bar_sessions"] = f"{b['session'].min()} .. {b['session'].max()}"
        row["bar_symbols"] = b["symbol"].nunique()
        row["sessions_not_13_bars"] = int((b["bars"] != 13).sum())
        row |= {c: int(b[c].sum()) for c in ANOMALIES}
        row["max_abs_bar_move_pct"] = b["max_bar_move_pct"].abs().max()
        rows.append(row)
    return pd.DataFrame(rows)


def bar_checks(data_live: Path, symbols, sessions, live_ext: dict, divs: pd.DataFrame):
    """Per symbol and session of ``sessions``: the raw bars' count, duplicated or out-of-grid
    starts, OHLC inconsistencies, zero volumes, the session's return and opening gap, its largest
    30-minute move and whether the next bar reversed it, its volume against the previous 20
    sessions' median, dividends with that ex-date, and the extension's overlap stats."""
    out = []
    for sym in symbols:
        b = pd.read_parquet(data_live / "bars_30min" / f"{sym}.parquet")
        ts = b["ts"].dt.tz_convert(TIMEZONE)
        b = b.assign(session=ts.dt.tz_localize(None).dt.normalize(), hm=ts.dt.strftime("%H:%M"))
        day = b.groupby("session").agg(
            open=("open", "first"), close=("close", "last"), volume=("volume", "sum")
        )
        vol20 = day["volume"].shift(1).rolling(20).median()
        info = live_ext["symbols"].get(sym, {})
        for s in sessions:
            g = b[b["session"] == s]
            if g.empty:
                out.append({"symbol": sym, "session": s.date(), "bars": 0})
                continue
            prev = day["close"].shift(1).get(s, np.nan)
            r = g["close"].pct_change()
            big = r.abs().idxmax() if r.notna().any() else None
            reversed_ = bool(
                big is not None
                and big + 1 in r.index
                and np.sign(r[big + 1]) == -np.sign(r[big])
                and abs(r[big + 1]) > 0.5 * abs(r[big])
            )
            out.append(
                {
                    "symbol": sym,
                    "session": s.date(),
                    "bars": len(g),
                    "duplicated_ts": int(g["ts"].duplicated().sum()),
                    "off_grid_bars": int((~g["hm"].isin(BAR_STARTS)).sum()),
                    "ohlc_inconsistent": int(
                        (
                            (g["high"] < g[["open", "close"]].max(axis=1))
                            | (g["low"] > g[["open", "close"]].min(axis=1))
                            | (g["low"] <= 0)
                        ).sum()
                    ),
                    "zero_volume_bars": int((g["volume"] <= 0).sum()),
                    "return_pct": (day.loc[s, "close"] / prev - 1) * 100,
                    "gap_pct": (day.loc[s, "open"] / prev - 1) * 100,
                    "max_bar_move_pct": r[big] * 100 if big is not None else np.nan,
                    "max_bar_at": g.loc[big, "hm"] if big is not None else "",
                    "reversed_next_bar": reversed_,
                    "volume_vs_20d_median": day.loc[s, "volume"] / vol20.get(s, np.nan),
                    "dividend_ex_date": bool(
                        ((divs["symbol"] == sym) & (divs["ex_date"] == s)).any()
                    ),
                    "rescaled_source_by": info.get("rescaled_source_by", np.nan),
                    "volume_rescaled_by": info.get("volume_rescaled_by", np.nan),
                    "overlap_close_match": info.get("close_match_0.1pct", np.nan),
                }
            )
    return pd.DataFrame(out)


def plot_daily(daily: pd.DataFrame, path: Path) -> None:
    """The daily top-10 median |prediction| over both windows, the reference maximum marked."""
    fig, ax = figure(
        "Linear (developed): the daily top-10 predicted return, backtest year vs live",
        "Median |prediction| of the day's 10 largest, in bp; shaded: live (Alpaca data from 1 Sep)",
    )
    live = daily["window"] == "live"
    start = daily.loc[live, "period"].min()
    ax.axvspan(start, daily["period"].max(), color=GRID, alpha=0.6, lw=0)
    ax.annotate("live", xy=(start, 0), xytext=(6, 6), textcoords="offset points", color=TEXT_2)
    ax.plot(daily["period"], daily["top10_median_bp"], color=COLOR[LINEAR])
    ref_max = daily.loc[~live, "top10_median_bp"].max()
    ax.axhline(ref_max, color=TEXT_2, lw=1.2, ls="--")
    ax.annotate(
        f"reference maximum {ref_max:.0f} bp",
        xy=(daily["period"].min(), ref_max),
        xytext=(0, 6),
        textcoords="offset points",
        color=TEXT_2,
        fontsize=12,
    )
    for day, text in ((EVENT, "6 Nov"), (LIVE_MAX, "24 Nov")):
        v = daily.set_index("period").loc[day, "top10_median_bp"]
        ax.plot([day], [v], "o", color=COLOR[LINEAR], ms=8, mec="white", mew=2)
        ax.annotate(
            f"{text}: {v:.0f} bp",
            xy=(day, v),
            xytext=(-12, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=12,
        )
    ax.set_ylabel("bp")
    ax.set_ylim(0, None)
    save(fig, path, daily)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pilot-root", type=Path, default=I.PILOT)
    ap.add_argument("--data-live", type=Path, default=None)
    ap.add_argument("--nov-run", default="v29_2026-11-30")
    args = ap.parse_args()
    os.cpu_count = lambda: int(os.environ.get("ML4T_WORKERS", "4"))
    t0 = time.time()
    root = args.pilot_root
    data_live = args.data_live or root / "data_live"
    nov_run = root / "runs" / "live" / args.nov_run
    tables = out_dir("tables")
    md = []

    ref = I.frames(DATA, "ref", I.ref_keep)
    live = I.frames(data_live, "live", I.live_keep, next_session=True)
    sep_oct = I.live_folds(data_live)
    universe = I.fold_universe(nov_run, I.NOV_FOLD)
    start = pd.Timestamp(I.LIVE_PATH[0])
    in_ref = ref["period"].between(*I.REF)
    ref_u = ref[in_ref & ref["symbol"].isin(universe)]
    live_u = live[(live["period"] >= start) & live["symbol"].isin(universe)]
    m_ref, m_live = multiplier(ref[in_ref]), multiplier(live[live["period"] >= start])
    print(
        f"universe {len(universe)} names; reference {ref_u['period'].nunique()} sessions, "
        f"{len(ref_u)} rows; live {live_u['period'].nunique()} sessions, {len(live_u)} rows "
        f"({live_u['period'].min().date()} .. {live_u['period'].max().date()})",
        flush=True,
    )

    # 1. feature and prediction drift
    nov_model = nov_run / "folds" / I.NOV_FOLD / "model"
    drift = feature_drift(ref_u, live_u, nov_model, float(m_live.median()))
    drift.to_csv(tables / "P1-3_feature_drift.csv", index=False)
    by_family = drift.groupby("family").agg(
        features=("psi", "size"),
        psi_median=("psi", "median"),
        psi_over_0_25=("psi", lambda s: int((s > 0.25).sum())),
        psi_over_0_1=("psi", lambda s: int((s > 0.1).sum())),
        placebo_median=("psi_placebo", "median"),
    )
    by_family = by_family.sort_values("psi_median", ascending=False).reset_index()
    by_family.to_csv(tables / "P1-3_feature_drift_by_family.csv", index=False)
    ref_preds = test_predictions(I.V29)
    ref_preds = ref_preds[ref_preds["period"].between(*I.REF)]
    live_preds = pd.concat(
        [fold_predictions(sep_oct, f) for f in folds_of(sep_oct)]
        + [fold_predictions(nov_run, I.NOV_FOLD)],
        ignore_index=True,
    )
    daily, pred_drift = prediction_drift(ref_preds, live_preds, m_ref, m_live)
    plot_daily(daily, out_dir("figures") / "P1-3_daily_top10.png")
    pred_drift.to_csv(tables / "P1-3_prediction_drift.csv", index=False)
    ref_d, live_d = (
        daily.loc[daily["window"] == w, "top10_median_bp"] for w in ("reference", "live")
    )
    facts = {
        "live_sessions_above_ref_max": int((live_d > ref_d.max()).sum()),
        "live_sessions_above_ref_p90": int((live_d > ref_d.quantile(0.9)).sum()),
        "live_sessions": len(live_d),
        "sum_pred_shift_bp": float(drift["pred_shift_bp"].sum()),
        "mean_pred_bp_ref": float(ref_preds["prediction"].mean() * 1e4),
        "mean_pred_bp_live": float(live_preds["prediction"].mean() * 1e4),
        "live_folds": {
            f: {k: fold_meta(sep_oct, f)[k] for k in ("fit_end", "n_universe")}
            | {"val_net_sharpe": recorded_val_sharpe(sep_oct, f)}
            for f in folds_of(sep_oct)
        },
    }
    print(facts, flush=True)
    md += [
        "## 1. Top-10 drifted features",
        md_table(
            I.fmt(
                drift.head(10)[
                    [
                        "feature",
                        "family",
                        "psi",
                        "psi_placebo",
                        "ks",
                        "ks_p_sessions",
                        "median_ref",
                        "median_live",
                        "pred_shift_bp",
                    ]
                ],
                {
                    "psi": 3,
                    "psi_placebo": 3,
                    "ks": 3,
                    "ks_p_sessions": 4,
                    "median_ref": 4,
                    "median_live": 4,
                    "pred_shift_bp": 2,
                },
            )
        ),
        "",
        md_table(I.fmt(by_family, {"psi_median": 3, "placebo_median": 3})),
        "",
        json.dumps(facts),
        "",
        md_table(
            I.fmt(
                pred_drift,
                {c: 2 for c in pred_drift.columns if c.startswith(("median", "p90", "max"))}
                | {"psi": 3, "ks": 3, "ks_p": 4},
            )
        ),
    ]

    # 2. the live days above the reference year's maximum
    live_days = daily[daily["window"] == "live"]
    days = list(live_days.loc[live_days["top10_median_bp"] > ref_d.max(), "period"])
    names, feats, gap = peak_drivers(live, ref_u, nov_run, universe, days)
    names.to_csv(tables / "P1-3_peak_names.csv", index=False)
    feats.to_csv(tables / "P1-3_peak_features.csv", index=False)
    live_ext = json.loads((data_live / "live_extension.json").read_text())
    divs = pd.read_parquet(data_live / "dividends.parquet")
    sessions = nyse_sessions()
    bars = pd.concat(
        [
            bar_checks(
                data_live,
                [*names.loc[names["day"] == day.date(), "symbol"].unique(), "VOO", "QQQ"],
                sessions[sessions <= day][-BAR_SESSIONS:],
                live_ext,
                divs,
            ).assign(day=day.date())
            for day in days
        ],
        ignore_index=True,
    )
    bars = bars[["day", *bars.columns[:-1]]]
    bars.to_csv(tables / "P1-3_peak_bars.csv", index=False)
    peaks = peak_days(days, daily, live_u, names, feats, bars)
    peaks.to_csv(tables / "P1-3_peak_days.csv", index=False)
    read_of = peaks.set_index("day")["reads_session"]
    jun_aug = daily[daily["period"].between("2026-06-01", "2026-08-31")]
    summary = {
        "reconstruction_max_abs_bp": gap,
        "jun_aug_max_top10_bp": float(jun_aug["top10_median_bp"].max()),
        "peak_days": [str(d.date()) for d in days],
    }
    print(f"peak days: {summary}", flush=True)
    print(peaks.drop(columns=["drivers", "offsets"]).round(2).to_string(index=False))
    heads = names.drop_duplicates(["day", "symbol"])[
        ["day", "symbol", "prediction_bp", "realized_bp"]
    ]
    md += [
        "## 2. The live days above the reference maximum",
        json.dumps(summary),
        md_table(I.fmt(peaks.T.reset_index(), 2)),
        "",
        md_table(I.fmt(heads, {"prediction_bp": 1, "realized_bp": 1})),
        "",
        md_table(
            I.fmt(
                names[names["rank"] <= 3][
                    [
                        "day",
                        "symbol",
                        "rank",
                        "feature",
                        "value",
                        "ref_percentile",
                        "model_z",
                        "contrib_bp",
                        "share_of_prediction",
                    ]
                ],
                {
                    "value": 4,
                    "ref_percentile": 2,
                    "model_z": 2,
                    "contrib_bp": 1,
                    "share_of_prediction": 2,
                },
            )
        ),
        "",
        md_table(
            I.fmt(
                feats.groupby("day").head(6),
                {"contrib_bp": 1, "contrib_bp_other_nov_median": 1},
            )
        ),
        "",
        md_table(
            I.fmt(
                bars[bars["session"] == bars["day"].map(read_of)],
                {
                    "return_pct": 1,
                    "gap_pct": 1,
                    "max_bar_move_pct": 1,
                    "volume_vs_20d_median": 2,
                    "volume_rescaled_by": 3,
                },
            )
        ),
    ]

    # 3. and 4.
    md += half_day(ref, live, live_preds, nov_run, root / "results" / "field_eval" / "recs", tables)
    md += nightly(root, data_live, ref, live, tables)

    (I.WORK / "P1-3_tables.md").write_text("\n\n".join(md) + "\n")
    print(
        f"P1-3 done in {time.time() - t0:.0f} s; tables in {tables}, Markdown in "
        f"{I.WORK / 'P1-3_tables.md'}"
    )


if __name__ == "__main__":
    main()
