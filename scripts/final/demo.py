"""P2-3, the demo: one session's recommended portfolio rebuilt from the frozen model and the data,
and the recommendation email the field pilot sends for it.

    python scripts/final/demo.py --date YYYY-MM-DD [--data-dir DIR] [--capital 20000]
        [--out results/final/demo/<date>]

D = --date, an NYSE session.

1. The model: Linear (developed) (v29), never refitted here. For D in the frozen test path
   (2020-01 .. 2026-08) it is the saved fold of D's month, runs/report/v29/folds/F<YYYY-MM>/model.
   After it (the pilot's dates) it is that month's fold from the pilot's live runs,
   <pilot>/runs/live/v29_<D> (else the latest v29_* run of the month), which
   scripts/field_eval/recommend.py fits every evening; <pilot> is $ML4T_PILOT_REPO, else this
   repository, and the data then defaults to <pilot>/data_live. A month with neither stops and
   says what is needed: a live run of that month, i.e. a refit as recommend.py does it.
2. The features: v29's frames built from the bars before D's open only (checked), plus one
   placeholder 09:30 bar on D per symbol, OHLC = its last close (recommend.py's), so that D's row
   exists. Every feature of that row reads the previous session or earlier (a per-symbol shift,
   checked by ``ml4trading.testing.assert_causal`` in the tests), so the placeholder never
   reaches a prediction. D's rows are the symbols the data has on D, as in the walk-forward: only
   that a row exists is read from D. For the session after the data's last, they are the symbols
   with a bar on that last session, as in recommend.py. The frames cover the whole pool and its
   whole history, which is what the build costs: a cumulative VWAP and the recursive averages
   would shift on a trimmed history, and the ranks, the imputation of a missing value and the
   volatility scale are taken over the pool's cross-section of the session, not the universe's.
3. The predictions: the fold's model applied to D's rows of the pool, as the walk-forward predicts
   its test month, then the fold's universe. Check against the run's saved predictions of D: the
   same symbols, each within ``common.TOL`` (most are equal bit for bit; the others differ in
   their last bits, as the matrix product rounds by how many rows it multiplies at once and the
   walk-forward multiplied the whole month), and the saved predictions make the same portfolio.
4. The portfolio: the backtest's trader (target_weights) and sizing (size_shares) on a fresh
   account of --capital, the entry price estimated by the last close before D, as in
   recommend.py. Check: the names and sides of the frozen backtest's book on D (its share counts
   differ: its account is not --capital, it enters at D's actual open and it carries the previous
   session's book); on a pilot date, the pilot's own recommendation,
   <pilot>/results/field_eval/recs/<D>.csv.
5. The email: scripts/field_eval/build_mail.py's ``build`` for a placeholder participant of the
   recommendation group (no real name or address), with a demo subject. Its text assumes the
   pilot's $20,000 account.

Writes to --out: portfolio.csv (recs/<D>.csv's columns), predictions.csv (every universe
prediction of D beside the saved one), email.html, email.txt, email.subject and checks.json; prints
the checks, the portfolio and the email's path. ML4T_WORKERS (default 4) caps the feature build's
processes. Exits 1 if, on the frozen path, the predictions fail their check or the saved ones make
another portfolio.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from common import LINEAR, METHODS, OUT, ROOT, TOL, run_dir_of, saved_backtest

from ml4trading.config import TIMEZONE, RunConfig
from ml4trading.data import all_symbols, load_bars, load_dividends
from ml4trading.models import get_model
from ml4trading.models.learned.linear import CATEGORICAL, LinearArtifact
from ml4trading.models.learned.risk_adjust import scale_predictions, target_volatility
from ml4trading.periods import nyse_sessions
from ml4trading.sizing import size_shares
from ml4trading.trader import target_weights

sys.path.insert(0, str(ROOT / "scripts" / "field_eval"))
import build_mail  # noqa: E402  (read-only: the pilot's own email rendering)

FROZEN = run_dir_of(METHODS[LINEAR])
#: The pilot's clone of the repository (data_live/, runs/live/, results/field_eval/recs/).
PILOT = Path(os.environ.get("ML4T_PILOT_REPO", ROOT))
#: The demo's recipient: a placeholder of the recommendation group, never a real participant.
DEMO_PERSON = {
    "participant_id": "DEMO",
    "first_name": "Demo participant",
    "group": "recommendation",
    "stratum": "demo",
    "self": "0",
}
#: recommend.py's recs/<D>.csv columns.
RECS_COLUMNS = [
    "date",
    "symbol",
    "side",
    "weight",
    "dollars",
    "shares",
    "ref_price_prev_close",
    "pred_return_bp",
]


def fold_name(day: pd.Timestamp) -> str:
    """The walk-forward fold whose test month holds ``day``: F<YYYY-MM>."""
    return f"F{day:%Y-%m}"


@dataclass(frozen=True)
class Source:
    """Where D's model comes from: the run directory, its fold of D's month, and whether it is
    the frozen walk-forward or one of the pilot's live runs."""

    run: Path
    fold: str
    live: bool

    @property
    def fold_dir(self) -> Path:
        return self.run / "folds" / self.fold


def model_source(day: pd.Timestamp, frozen: Path, live_runs: Path) -> Source:
    """D's fold model: the frozen run's fold of D's month; else the live run of D itself; else
    the latest live run (by name) of D's month. Raises SystemExit, saying what is needed, when
    there is none."""
    fold = fold_name(day)
    if (frozen / "folds" / fold / "model").is_dir():
        return Source(frozen, fold, live=False)
    own = live_runs / f"v29_{day.date()}"
    month = sorted(live_runs.glob(f"v29_{day:%Y-%m}-*")) if live_runs.is_dir() else []
    for run in [own, *reversed(month)]:
        if (run / "folds" / fold / "model").is_dir():
            return Source(run, fold, live=True)
    raise SystemExit(
        f"no saved model for {fold}: the frozen path {frozen} covers 2020-01 .. 2026-08 and "
        f"{live_runs} holds no live run of {day:%Y-%m}. Needed: the pilot's live run of that month "
        f"(set ML4T_PILOT_REPO to the pilot's folder), or a refit of the month's fold as "
        f"scripts/field_eval/recommend.py does it (it trains the fold of the session after its "
        f"data's last; minutes, not seconds, so this demo does not refit)."
    )


def check_session(day: pd.Timestamp) -> None:
    sessions = nyse_sessions()
    if day not in sessions:
        after = sessions[sessions > day]
        nxt = f"; the next one is {after[0].date()}" if len(after) else ""
        raise SystemExit(f"{day.date()} is not an NYSE session{nxt}")


def session_inputs(
    data_dir: Path, symbols: list[str], day: pd.Timestamp
) -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    """(bars, dividends, last closes, info) for D's features: every bar before D's open plus one
    placeholder 09:30 bar on D per symbol of D's rows (module docstring, 2), the dividends with
    an ex-date before D, each symbol's last close before D, and how D's rows were chosen. Raises
    unless every bar but the placeholders is before D's open."""
    open_ts = pd.Timestamp(f"{day.date()} 09:30", tz=TIMEZONE)
    loaded = load_bars(data_dir, symbols, end=day + pd.Timedelta(days=1))
    on_day = loaded["ts"] >= open_ts.normalize()
    trading_on_day = set(loaded.loc[on_day, "symbol"])  # only that a row exists
    bars = loaded[~on_day].reset_index(drop=True)
    del loaded
    if bars.empty:
        raise SystemExit(f"{data_dir} has no bars before {day.date()}")
    if bars["ts"].max() >= open_ts:
        raise RuntimeError("a bar at or after D's open reached the features")
    last = bars.groupby("symbol", sort=True).tail(1).set_index("symbol")
    sessions = last["ts"].dt.tz_convert(TIMEZONE).dt.tz_localize(None).dt.normalize()
    prev_session = sessions.max()
    trading_on_prev = set(sessions.index[sessions == prev_session])
    if trading_on_day:
        # a symbol with no bar before D has no features: its walk-forward row predicts nothing
        rows, rule = trading_on_day & set(last.index), "the symbols trading on D (walk-forward)"
    else:
        calendar = nyse_sessions()
        nxt = calendar[calendar > prev_session][0]
        if day != nxt:
            raise SystemExit(
                f"{data_dir} ends {prev_session.date()}: it has no bars on {day.date()}, which is "
                f"not the next session ({nxt.date()}); extend the data first"
            )
        rows, rule = trading_on_prev, f"the symbols trading on {prev_session.date()} (recommend.py)"
    names = sorted(rows)
    c = last.loc[names, "close"].to_numpy()
    placeholder = pd.DataFrame(
        {
            "ts": open_ts,
            "symbol": names,
            "open": c,
            "high": c,
            "low": c,
            "close": c,
            "volume": last.loc[names, "volume"].to_numpy(),
        }
    )
    placeholder["ts"] = placeholder["ts"].astype(bars["ts"].dtype)
    bars = pd.concat([bars, placeholder[bars.columns]], ignore_index=True)
    bars = bars.sort_values(["symbol", "ts"], kind="stable").reset_index(drop=True)
    divs = load_dividends(data_dir, symbols)
    divs = divs[pd.to_datetime(divs["ex_date"]) < day].reset_index(drop=True)
    info = {
        "data_dir": str(data_dir),
        "bars_before": str(bars.loc[bars["ts"] < open_ts, "ts"].max()),
        "previous_session": str(prev_session.date()),
        "rows_rule": rule,
        "rows": len(rows),
        "rows_trading_on_D": len(trading_on_day),
        "rows_trading_on_previous_session": len(trading_on_prev),
    }
    closes = dict(zip(last.index, last["close"].astype(float), strict=True))
    return bars, divs, closes, info


def predict_day(model, artifact: LinearArtifact, frames, day: pd.Timestamp) -> pd.DataFrame:
    """D's predictions of every pool row (period, symbol, prediction), as
    ``LearnedModel.fit_predict_fold`` predicts a fold's window, without its fit: the artifact on
    the rows' features (imputed by the period's median over the pool), times the period's median
    sigma under ``risk_adjust: vol``; a row without a sigma predicts NaN and is dropped."""
    if model.smooth_halflife > 0:
        raise ValueError("a smoothed model also reads the rows before D; v29 has none")
    panel = frames.panel
    at = np.flatnonzero((panel["session"] == day).to_numpy())
    rows = panel.iloc[at]
    keys = pd.MultiIndex.from_arrays([rows["period"], rows["symbol"]], names=["period", "symbol"])
    predicted = artifact.predict(frames.X.iloc[at].set_axis(keys))
    sigma = target_volatility(panel, model.risk_adjust, model.vol_window)
    if sigma is not None:
        predicted = scale_predictions(
            predicted, sigma[at], rows["period"].to_numpy(), model.risk_adjust
        )
    out = pd.DataFrame(
        {"period": rows["period"].to_numpy(), "symbol": rows["symbol"].to_numpy()}
    ).assign(prediction=predicted)
    return out.dropna(subset=["prediction"]).reset_index(drop=True)


def compare_predictions(rebuilt: pd.DataFrame, saved: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """(rebuilt beside saved per symbol, the check): the same symbols, each prediction within
    ``TOL`` of the saved one, and how many are equal bit for bit. The features of D's rows are
    the walk-forward's bit for bit; a prediction can still differ in its last bits, as the
    matrix product's float64 rounding moves with the number of rows multiplied at once (the
    walk-forward multiplies its whole test month, this D's rows)."""
    both = rebuilt[["symbol", "prediction"]].merge(
        saved[["symbol", "prediction"]].rename(columns={"prediction": "saved_prediction"}),
        on="symbol",
        how="outer",
    )
    both["diff"] = both["prediction"] - both["saved_prediction"]
    paired = both.dropna(subset=["prediction", "saved_prediction"])
    check = {
        "n_rebuilt": len(rebuilt),
        "n_saved": len(saved),
        "only_rebuilt": sorted(both.loc[both["saved_prediction"].isna(), "symbol"]),
        "only_saved": sorted(both.loc[both["prediction"].isna(), "symbol"]),
        "n_bit_identical": int((paired["diff"] == 0.0).sum()),
        "max_abs_diff": float(paired["diff"].abs().max()) if len(paired) else None,
        "tolerance": TOL,
    }
    check["match"] = bool(
        len(saved) > 0
        and not check["only_rebuilt"]
        and not check["only_saved"]
        and check["max_abs_diff"] <= TOL
    )
    return both.sort_values("prediction", na_position="last"), check


def recommendation_rows(
    day: pd.Timestamp,
    weights: dict,
    shares: dict,
    predictions: dict,
    prices: dict,
    capital: float,
) -> list[dict]:
    """recommend.py's recs/<D>.csv rows, largest |weight| first: side, weight, dollars, signed
    whole shares, the entry-price estimate and the predicted return in bp."""
    rows = []
    for s, wt in sorted(weights.items(), key=lambda kv: -abs(kv[1])):
        rows.append(
            {
                "date": str(day.date()),
                "symbol": s,
                "side": "BUY" if wt > 0 else "SHORT",
                "weight": round(wt, 4),
                "dollars": round(wt * capital, 2),
                "shares": int(shares.get(s, 0)),
                "ref_price_prev_close": prices[s],
                "pred_return_bp": round(predictions[s] * 1e4, 1),
            }
        )
    return rows


def portfolio(
    preds: pd.DataFrame, closes: dict, cfg: RunConfig, capital: float, day: pd.Timestamp
) -> list[dict]:
    """D's recommended portfolio (``recommendation_rows``) from its predictions, as recommend.py
    makes it: the backtest's trader and sizing on a fresh account of ``capital``, every entry
    price estimated by the symbol's last close before D. The rows go to the trader in symbol
    order, as the backtest's book hands them."""
    scores = preds.assign(open_px=preds["symbol"].map(closes)).sort_values("symbol")
    weights = target_weights(
        scores[["symbol", "prediction", "open_px"]],
        trader=cfg.trader,
        costs=cfg.costs,
        capital=capital,
        hold_overnight=cfg.hold_overnight,
    )
    prices = dict(zip(scores["symbol"], scores["open_px"], strict=True))
    shares = size_shares(weights, prices, capital, {}, {}, trader=cfg.trader, costs=cfg.costs)
    predictions = dict(zip(scores["symbol"], scores["prediction"], strict=True))
    return recommendation_rows(day, weights, shares, predictions, prices, capital)


def compare_books(ours: dict[str, int], theirs: dict[str, int]) -> dict:
    """Names and sides of two books ({symbol: signed shares}, zeros left out)."""
    side = {s: int(np.sign(n)) for s, n in ours.items() if n}
    other = {s: int(np.sign(n)) for s, n in theirs.items() if n}
    both = sorted(set(side) & set(other))
    return {
        "same_names_and_sides": side == other,
        "only_demo": sorted(set(side) - set(other)),
        "only_other": sorted(set(other) - set(side)),
        "opposite_side": [s for s in both if side[s] != other[s]],
    }


def signed_shares(rows: list[dict]) -> dict[str, int]:
    return {r["symbol"]: r["shares"] for r in rows}


def backtest_check(day: pd.Timestamp, rows: list[dict]) -> dict:
    """The demo's names and sides against the frozen backtest's book on D (its shares after D's
    trades), and the account that book was sized on."""
    book = pd.read_csv(saved_backtest(FROZEN, "book.csv"), parse_dates=["period"])
    if not (book["period"] == day).any():
        return {"traded": False, "why": "the backtest does not trade D (no next open to exit at)"}
    pos = pd.read_csv(saved_backtest(FROZEN, "positions.csv"), parse_dates=["period"])
    held = pos[(pos["period"] == day) & (pos["shares"] != 0)]
    theirs = dict(zip(held["symbol"], held["shares"].astype(int), strict=True))
    equity = float(book.loc[book["period"] == day, "equity_before"].iloc[0])
    return {
        "traded": True,
        "equity_before": round(equity, 2),
        "shares": theirs,
    } | compare_books(signed_shares(rows), theirs)


def pilot_check(day: pd.Timestamp, rows: list[dict]) -> dict | None:
    """The demo's portfolio against the pilot's own recommendation of D, if it has one: every
    column but the date identical, and the names and sides."""
    path = PILOT / "results" / "field_eval" / "recs" / f"{day.date()}.csv"
    if not path.exists():
        return None
    theirs = pd.read_csv(path)
    ours = pd.DataFrame(rows, columns=RECS_COLUMNS)
    same = len(ours) == len(theirs) and all(
        (ours[k].to_numpy() == theirs[k].to_numpy()).all() for k in RECS_COLUMNS[1:]
    )
    pilot = dict(zip(theirs["symbol"], theirs["shares"].astype(int), strict=True))
    return {"file": str(path), "identical": bool(same)} | compare_books(signed_shares(rows), pilot)


def render_email(rows: list[dict], day: pd.Timestamp) -> tuple[str, str, str]:
    """(html, text, subject) of D's recommendation email for ``DEMO_PERSON``: build_mail's body
    (a fresh account: no ledger state), with a demo subject in place of the pilot's day count."""
    html, text, _ = build_mail.build(rows, DEMO_PERSON, str(day.date()))
    return html, text, f"[Demo] ML4Trading recommendations for {day:%a %b %-d, %Y}"


def verdict(check: dict, run: str) -> str:
    if not check["n_saved"]:
        return f"no saved prediction of D in {run} to check against"
    head = "match" if check["match"] else "DIFFER from"
    return (
        f"{head} the saved ones: {check['n_bit_identical']} of {check['n_saved']} bit for bit, "
        f"max |diff| {check['max_abs_diff']:.2g} (tolerance {TOL:g}), only rebuilt "
        f"{check['only_rebuilt']}, only saved {check['only_saved']}"
    )


def print_book_check(name: str, check: dict | None, day: pd.Timestamp) -> None:
    if check is None:
        print(f"{name}: none saved for {day.date()}")
    elif not check.get("traded", True):
        print(f"{name}: {check['why']}")
    else:
        same = check["same_names_and_sides"]
        line = f"{name}: {'same' if same else 'DIFFERENT'} names and sides"
        if not same:
            line += (
                f" (only demo {check['only_demo']}, only {name} {check['only_other']}, "
                f"opposite {check['opposite_side']})"
            )
        if "identical" in check:
            line += f"; identical rows: {check['identical']}"
        print(line)
        if name == "backtest":
            print(
                f"  its share counts differ by design: that account had "
                f"${check['equity_before']:,.0f} on D, entered at D's open and carried its book"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--date", required=True, help="the NYSE session D (YYYY-MM-DD)")
    ap.add_argument("--data-dir", type=Path, default=None, help="default: data, or data_live")
    ap.add_argument("--capital", type=float, default=20000.0)
    ap.add_argument("--out", type=Path, default=None, help="default: results/final/demo/<date>")
    args = ap.parse_args()
    t0 = time.time()
    # The feature build sizes its process pool from os.cpu_count(); cap it as recommend.py does.
    workers = int(os.environ.get("ML4T_WORKERS", "4"))
    os.cpu_count = lambda: workers

    # 1. the model
    day = pd.Timestamp(args.date)
    check_session(day)
    src = model_source(day, FROZEN, PILOT / "runs" / "live")
    data_dir = args.data_dir or (PILOT / "data_live" if src.live else ROOT / "data")
    run = json.loads((src.run / "run.json").read_text())
    frozen = json.loads((FROZEN / "run.json").read_text())["config"]
    for sec in ("method", "K", "model", "selector", "trader", "costs"):
        if run["config"][sec] != frozen[sec]:
            raise ValueError(f"{src.run}: {sec} is not v29's")
    cfg = RunConfig.from_dict(run["config"])
    fj = json.loads((src.fold_dir / "fold.json").read_text())
    if not pd.Timestamp(fj["test"][0]) <= day <= pd.Timestamp(fj["test"][1]):
        raise ValueError(f"{src.fold_dir}: D is outside the fold's test window {fj['test']}")
    if pd.Timestamp(fj["fit_end"]) >= day:
        raise ValueError(f"{src.fold_dir}: the fold's fit reaches D ({fj['fit_end']})")
    universe = set(json.loads((src.fold_dir / "universe.json").read_text()))
    artifact = LinearArtifact.load(src.fold_dir / "model")
    if CATEGORICAL in artifact.feature_names():  # the pool's symbol codes would be read
        raise ValueError(f"{src.fold_dir}: the model reads the symbol codes ({CATEGORICAL})")
    manifest = data_dir / "MANIFEST.json"
    same_data = manifest.exists() and json.loads(manifest.read_text()) == run["data_manifest"]
    print(
        f"D = {day.date()}: model {src.fold_dir.relative_to(src.run.parent)} "
        f"({'live' if src.live else 'frozen'}, fit to {fj['fit_end']}), universe {len(universe)}; "
        f"data {data_dir} ({'the' if same_data else 'NOT the'} run's own input)",
        flush=True,
    )

    # 2. the features, 3. the predictions
    model = get_model(cfg.method)(**cfg.model)
    pool = model.symbol_pool(all_symbols(data_dir))
    bars, divs, closes, info = session_inputs(data_dir, model.loaded_symbols(pool), day)
    print(
        f"features from the bars before D's open (the last at {info['bars_before']}); "
        f"D's rows: {info['rows']}, {info['rows_rule']}",
        flush=True,
    )
    t1 = time.time()
    frames = model.build_frames(bars, divs, cfg.K, pool)
    t_build = time.time() - t1
    del bars
    preds = predict_day(model, artifact, frames, day)
    del frames
    preds = preds[preds["symbol"].isin(universe)].reset_index(drop=True)
    saved = pd.read_parquet(src.fold_dir / "predictions.parquet")
    saved = saved[saved["period"] == day]
    table, pred_check = compare_predictions(preds, saved)
    print(f"predictions of D: {len(preds)}; {verdict(pred_check, src.run.name)}", flush=True)
    if not same_data and not pred_check["match"]:
        print(
            "  expected: the data is not the run's own input, and a bar it changed before D "
            "moves the predictions (data_live is pulled again every evening)",
            flush=True,
        )

    # 4. the portfolio
    rows = portfolio(preds, closes, cfg, args.capital, day)
    same_book = None
    if len(saved):
        same_book = rows == portfolio(saved, closes, cfg, args.capital, day)
        pred_check["portfolio_of_saved_predictions_identical"] = same_book
    if src.live:
        book_check = {"pilot_recommendation": pilot_check(day, rows)}
    else:
        book_check = {"backtest": backtest_check(day, rows)}

    # 5. the email, and the files
    out = args.out or OUT / "demo" / str(day.date())
    out.mkdir(parents=True, exist_ok=True)
    book = pd.DataFrame(rows, columns=RECS_COLUMNS)
    book.to_csv(out / "portfolio.csv", index=False)
    table.assign(ref_price_prev_close=table["symbol"].map(closes)).to_csv(
        out / "predictions.csv", index=False
    )
    html, text, subject = render_email(rows, day)
    (out / "email.html").write_text(html)
    (out / "email.txt").write_text(text)
    (out / "email.subject").write_text(subject)
    seconds = {"feature_build": round(t_build, 1), "total": round(time.time() - t0, 1)}
    checks = {
        "date": str(day.date()),
        "model": str(src.fold_dir),
        "live": src.live,
        "fit_end": fj["fit_end"],
        "capital": args.capital,
        "data_is_the_runs_input": same_data,
        "inputs": info,
        "predictions": pred_check,
        **book_check,
        "workers": workers,
        "seconds": seconds,
    }
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n")

    print(
        f"\nRecommended portfolio for {day.date()}: ${args.capital:,.0f} fresh account, entry "
        f"estimated by the {info['previous_session']} close, {len(book)} names, gross "
        f"{book['weight'].abs().sum():.0%}"
    )
    print(book.drop(columns="date").to_string(index=False) + "\n")
    if same_book is not None:
        print(f"portfolio of the saved predictions: {'identical' if same_book else 'DIFFERENT'}")
    for name, check in book_check.items():
        print_book_check(name, check, day)
    print(f"\nemail: {out / 'email.html'} (and email.txt)\n{seconds['total']:.0f}s in all")
    if not src.live and not (pred_check["match"] and same_book):
        sys.exit(1)


if __name__ == "__main__":
    main()
