"""P1-3's inputs: Linear (developed)'s (v29's) features of the backtest data and of the pilot's live
data, the pilot model's live folds for September and October 2026, and the linear model's
decomposition of a prediction into per-feature contributions.

Imported by ``p1_3_drift.py`` and ``p1_3_checks.py``; nothing here is run on its own.

- ``frames(data_dir, tag, keep, next_session)``: v29's frames built on ``data_dir`` (its pool,
  its 181 fit columns, the panel's realized return ``y`` and the trailing volatility ``sigma``
  that ``risk_adjust: vol`` divides by), cached under runs/final/drift/ by the data's manifest.
  With ``next_session`` a placeholder 09:30 bar is added on the session after the data's last,
  as scripts/field_eval/recommend.py does, so that the row of that session exists (every feature
  of it reads the previous close or earlier).
- ``live_folds(data_live)``: the live folds F2026-09 and F2026-10, trained exactly as
  recommend.py trains the month of its next session (v29's frozen configuration, unchanged; only
  the path is set), into runs/final/drift/. The pilot's own November fold is the pilot operator's.
- ``decompose(model_dir, rows)``: prediction = m_t x (sum_j coef_j z_j + intercept), z_j the
  model's standardized (imputed) feature, m_t the period's median sigma over the pool.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from common import LINEAR, METHODS, ROOT, load_run, run_dir_of

from ml4trading.config import SESSION_MINUTES, TIMEZONE
from ml4trading.data import all_symbols, load_bars, load_dividends
from ml4trading.features import load_feature_set
from ml4trading.models import get_model
from ml4trading.models.learned.linear import CATEGORICAL, LinearArtifact, impute_by_period
from ml4trading.models.learned.risk_adjust import target_volatility
from ml4trading.periods import nyse_sessions
from ml4trading.train import train

sys.path.insert(0, str(ROOT / "scripts" / "field_eval"))
from recommend import flat_overrides  # noqa: E402

#: The pilot's clone of the repository (data_live/, runs/live/, results/field_eval/):
#: $ML4T_PILOT_REPO, else this repository, as when the script runs in the pilot's own clone.
PILOT = Path(os.environ.get("ML4T_PILOT_REPO", ROOT))
WORK = ROOT / "runs" / "final" / "drift"
V29 = METHODS[LINEAR]
#: The live folds this task fits (the pilot itself started with November's).
LIVE_PATH = ("2026-09-01", "2026-10-31")
#: The reference window: the backtest data's last year.
REF = (pd.Timestamp("2025-09-01"), pd.Timestamp("2026-08-31"))
#: Rows kept around each half session: its next session's row and the sessions before it.
HALF_DAY_SPAN = (pd.Timedelta(days=40), pd.Timedelta(days=10))
#: The trader's book size: the "top 10" of every daily statistic here.
TOP = 10
#: The pilot's November fold (the pilot operator's live runs hold it).
NOV_FOLD = "F2026-11"


def half_days(start="2020-01-01", end="2026-12-31") -> list[pd.Timestamp]:
    """The NYSE's November early closes (the day after Thanksgiving) from ``start`` to ``end``."""
    import pandas_market_calendars as mcal

    sched = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    close = sched["market_close"].dt.tz_convert(TIMEZONE)
    return [pd.Timestamp(d) for d in sched.index[(close.dt.hour < 16) & (sched.index.month == 11)]]


def next_sessions(days: list[pd.Timestamp]) -> list[pd.Timestamp]:
    """The NYSE session after each of ``days``."""
    sessions = nyse_sessions()
    return [sessions[sessions > d][0] for d in days]


def ref_keep(periods: pd.Series) -> pd.Series:
    """The backtest rows P1-3 reads: the reference window and the weeks around every half
    session's next session."""
    keep = (periods >= REF[0]) & (periods <= REF[1])
    for n in next_sessions(half_days(end=str(REF[1].date()))):
        keep |= (periods >= n - HALF_DAY_SPAN[0]) & (periods <= n + HALF_DAY_SPAN[1])
    return keep


def live_keep(periods: pd.Series) -> pd.Series:
    """The live rows P1-3 reads: from June 2026 (the overlap with the reference included)."""
    return periods >= pd.Timestamp("2026-06-01")


def fit_columns() -> list[str]:
    """v29's 181 fit columns, in the model's order: the feature set less the stock code."""
    cfg = load_run(V29)[1]
    return [c for c in load_feature_set(cfg.model["feature_set"]) if c != CATEGORICAL]


def _manifest_key(data_dir: Path) -> str:
    return hashlib.sha256((Path(data_dir) / "MANIFEST.json").read_bytes()).hexdigest()[:12]


def next_session_placeholder(bars: pd.DataFrame) -> pd.DataFrame:
    """``bars`` plus recommend.py's placeholder: one 09:30 bar on the next NYSE session (OHLC =
    the symbol's last close, volume = its last bar's) for every symbol with a bar on the data's
    last session."""
    last_ts = bars.groupby("symbol")["ts"].max()
    last_session = last_ts.max().tz_convert(TIMEZONE).tz_localize(None).normalize()
    sessions = nyse_sessions()
    nxt = sessions[sessions > last_session][0]
    on_last = last_ts[
        last_ts.dt.tz_convert(TIMEZONE).dt.tz_localize(None).dt.normalize() == last_session
    ]
    last_rows = bars.loc[bars.groupby("symbol")["ts"].idxmax()].set_index("symbol")
    last_rows = last_rows.loc[on_last.index]
    c = last_rows["close"].to_numpy()
    add = pd.DataFrame(
        {
            "ts": pd.Timestamp(f"{nxt.date()} 09:30", tz=TIMEZONE),
            "symbol": last_rows.index,
            "open": c,
            "high": c,
            "low": c,
            "close": c,
            "volume": last_rows["volume"].to_numpy(),
        }
    )
    add["ts"] = add["ts"].astype(bars["ts"].dtype)
    out = pd.concat([bars, add[bars.columns]], ignore_index=True)
    return out.sort_values(["symbol", "ts"], kind="stable").reset_index(drop=True)


def frames(data_dir: Path, tag: str, keep, next_session: bool = False) -> pd.DataFrame:
    """v29's frames on ``data_dir`` for the periods ``keep(periods)`` selects: one row per
    (period, symbol) of the pool with ``y``, ``sigma``, ``bars`` (how many 30-minute bars the
    session the row's features read -- the symbol's previous one -- had) and the 181 fit columns
    (float32, as the model reads them). Cached as runs/final/drift/frames_<tag>_<manifest>.parquet.
    """
    WORK.mkdir(parents=True, exist_ok=True)
    cache = WORK / f"frames_{tag}_{_manifest_key(data_dir)}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    _, cfg = load_run(V29)
    model = get_model(cfg.method)(**cfg.model)
    pool = model.symbol_pool(all_symbols(data_dir))
    loaded = model.loaded_symbols(pool)
    bars, divs = load_bars(data_dir, loaded), load_dividends(data_dir, loaded)
    if next_session:
        bars = next_session_placeholder(bars)
    built = model.build_frames(bars, divs, SESSION_MINUTES, pool)
    panel, X = built.panel, built.X
    sigma = target_volatility(panel, cfg.model["risk_adjust"], cfg.model["vol_window"])
    n_bars = (
        bars.assign(session=bars["ts"].dt.tz_convert(TIMEZONE).dt.tz_localize(None).dt.normalize())
        .groupby(["symbol", "session"])
        .size()
    )
    prev = panel.groupby("symbol")["session"].shift(1)
    read = pd.MultiIndex.from_arrays([panel["symbol"], prev])
    out = pd.DataFrame(
        {
            "period": panel["period"].to_numpy(),
            "symbol": panel["symbol"].to_numpy(),
            "y": panel["y"].to_numpy(),
            "sigma": sigma,
            "bars": n_bars.reindex(read).to_numpy(),
        }
    )
    cols = fit_columns()
    out = pd.concat([out, X[cols].reset_index(drop=True)], axis=1)
    out = out[keep(out["period"])].reset_index(drop=True)
    out.to_parquet(cache, index=False)
    return out


def live_folds(data_live: Path) -> Path:
    """The live folds F2026-09 and F2026-10 on ``data_live`` (trained once, then reused)."""
    out = WORK / f"v29_live_{LIVE_PATH[0][:7]}_{LIVE_PATH[1][:7]}_{_manifest_key(data_live)}"
    if (out / "run.json").exists():
        return out
    frozen, _ = load_run(V29)
    ov = flat_overrides(frozen["config"])
    ov["folds.path_start"], ov["folds.path_end"] = LIVE_PATH
    train(frozen["method"], out, Path(data_live), overrides=ov)
    return out


def fold_universe(run_dir: Path, fold: str) -> list[str]:
    return json.loads((run_dir_of(run_dir) / "folds" / fold / "universe.json").read_text())


def decompose(model_dir: Path, rows: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame, pd.Series]:
    """(prediction, per-feature contribution, m_t) of every row of ``rows`` (one or more whole
    periods of the pool, with ``period``, ``symbol``, ``sigma`` and the fit columns), as the
    fold's linear model makes them: features imputed by the period's median over the pool, then
    standardized; contribution_j = m_t x coef_j x z_j; prediction = sum_j contribution_j +
    m_t x intercept, NaN without a sigma. Indexed by (period, symbol)."""
    art = LinearArtifact.load(Path(model_dir))
    names = art.feature_names()
    X = rows.set_index(["period", "symbol"])
    Z = (impute_by_period(X[names].astype(np.float64)) - art.mean) / art.std
    sigma = X["sigma"].to_numpy(dtype=float)
    m = pd.Series(sigma, index=X.index).groupby(level="period").transform("median")
    m = m.where(np.isfinite(sigma))
    contrib = Z.mul(art.coef, axis=1).mul(m, axis=0)
    pred = contrib.sum(axis=1, min_count=1) + art.intercept * m
    return pred, contrib, m


def top_median(preds: pd.DataFrame) -> pd.Series:
    """Per period: the median |prediction| of the ``TOP`` names with the largest |prediction|."""
    a = preds.assign(a=preds["prediction"].abs())
    return a.groupby("period")["a"].apply(lambda s: s.nlargest(TOP).median())


def top_names(pred: pd.Series) -> pd.Index:
    """The (period, symbol) keys of each period's ``TOP`` largest |prediction| (``pred`` indexed
    by (period, symbol))."""
    return (
        pred.abs().groupby(level="period", group_keys=False).apply(lambda s: s.nlargest(TOP)).index
    )


def fmt(df: pd.DataFrame, digits: int | dict[str, int] = 2) -> pd.DataFrame:
    """``df`` for a Markdown table: every float column to ``digits`` places, or only the columns
    a dict names, each to its own."""
    out = df.copy()
    cols = (
        digits
        if isinstance(digits, dict)
        else {c: digits for c in out.columns if pd.api.types.is_float_dtype(out[c])}
    )
    for c, d in cols.items():
        out[c] = out[c].map(lambda v, d=d: f"{v:,.{d}f}" if pd.notna(v) else "")
    return out
