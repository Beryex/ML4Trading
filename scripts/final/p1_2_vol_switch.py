"""P1-2: a volatility switch between the model and VOO. Decided on validation only, then test is
run once.

    cd scripts/final && ../../.venv/bin/python p1_2_vol_switch.py   # about 4 minutes, 4 workers

No retraining: every book re-trades saved predictions (``common.retrade_val`` /
``retrade_test``); only which sessions hold the model's book and which hold VOO change.

1. The signal. sigma(d), VOO's 20-session realized volatility as of session d: the standard
   deviation (ddof 1) of its 20 daily close-to-close returns ending d, a session's close being
   its last 30-minute bar's close, price returns (``ml4trading.impact.liquidity``'s sigma, which
   keys the same number to the session after d, the open it is known before). On a decision
   session t, with d the session before t, the book follows the model if sigma(d) is above the
   q-th percentile (numpy's default linear interpolation) of sigma over the sessions in
   (d - 36 months, d], and holds 100% VOO otherwise; the decision holds until the next decision
   session. Cadence ``month``: the first session of each calendar month (each fold's start;
   inside a validation window, monthly decisions). Cadence ``5 sessions``: the first session of
   each 5-session block of the NYSE calendar (``ml4trading.periods.block_anchors``, the weekly
   momentum's blocks). Timing a book on recent volatility is the volatility-timing idea of
   Moreira & Muir (2017, "Volatility-managed portfolios", Journal of Finance 72(4)); here it
   switches between two books instead of scaling one.
   Grid (fixed before any run, 6 per model): q in QS x the two cadences.
2. The VOO sleeve. On a VOO session the model's predictions are replaced by VOO at +1% (the
   ``investment`` method's constant) and the session is traded under buy-and-hold VOO's own
   trader (one name, max_symbol_weight 1.0: the 70% per-name cap does not apply to the
   benchmark sleeve), through ``score_book``'s per-period ``traders``; VOO's K = 390 panel rows
   are added to the model's panel (a learned model's pool leaves the ETFs out). A switch goes
   through the book's normal costs: the first VOO session sells the model's book (exit spreads,
   commissions) and buys VOO in whole shares; the first model session after it sells VOO and
   buys the model's book.
3. Validation: every configuration's 80 validation accounts per model (Linear = v29, Hybrid =
   p3b), scored as train.py scores a candidate (``common.val_net_sharpe``), with the share of
   the account's days in the model; the baseline is always the model. Per configuration the
   80-fold mean and the paired difference to the baseline (``common.versus_baseline``).
4. Choices, on validation only, per model: (a) the configuration of the 6 with the best 80-fold
   mean; (b) the causal choice over the 7 candidates, the baseline first and then the grid in
   its order (``common.causal_choice``: month B deploys the candidate with the highest mean
   over folds F2020-01 .. B, ties to the earlier one).
5. Test, once: (a) and (b) of each model over the test path, one $20,000 account (the causal
   path holds each month's VOO sessions as that month's candidate says), with the share of
   test days in the model, the switches and the costs of the switch days; per calendar year
   beside the baseline and VOO.

Identity checks (exit 1 when one fails): the baseline's validation Sharpe == fold.json's
``candidate_val_net_sharpe`` in every fold and its test path == the run's saved metrics.json,
both on the panel with VOO's rows; a test path holding VOO every session == buy-and-hold VOO's
saved metrics.json; every decision reads sigma only up to the session before it; VOO's end
equity. Writes results/final/tables/P1-2_*.csv.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from functools import cache

import numpy as np
import pandas as pd
from common import (
    DATA,
    LINEAR,
    METHODS,
    RETRADED,
    VAL_MODELS,
    VOO_LABEL,
    baseline_val_failures,
    benchmark,
    choices,
    differing_from_saved,
    fold_meta,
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
    test_predictions,
    test_table,
    val_accounts,
    val_net_sharpe,
    val_predictions,
    voo_end_equity,
)

from ml4trading.config import BENCHMARK, TraderConfig
from ml4trading.data import load_bars, load_dividends
from ml4trading.impact import liquidity
from ml4trading.metrics import summarize_by_year
from ml4trading.periods import block_anchors, build_panel

WORKERS = 4
LOOKBACK_MONTHS = 36
QS = (50, 67, 80)
CADENCES = ("month", "5 sessions")
BLOCK_SESSIONS = 5
VOO_PREDICTION = 0.01  # the investment method's constant (ml4trading/models/constant_portfolio)
SIGNAL_START = pd.Timestamp("2019-01-01")  # the first validation window's first day
BASELINE = "baseline (always the model)"
#: label -> (q, cadence)
GRID = {f"q{q} {c}": (q, c) for q in QS for c in CADENCES}
CANDIDATES = {BASELINE: (None, "never"), **GRID}  # the causal choice's order
ALWAYS_VOO = "always VOO"  # the identity check against buy-and-hold VOO, not reported
BY_YEAR = ("net_sharpe", "cumulative_return", "max_drawdown", "net_profit")


# ---------------------------------------------------------------- the signal


def signal_inputs() -> tuple[pd.DatetimeIndex, pd.Series]:
    """(VOO's sessions, sigma(d) keyed by its as-of session d) -- module docstring, 1."""
    liq = liquidity(load_bars(DATA, [BENCHMARK]))
    sessions = pd.DatetimeIndex(liq["session"])
    return sessions, pd.Series(liq["sigma"].to_numpy()[1:], index=sessions[:-1], name="sigma")


def decision_sessions(sessions: pd.DatetimeIndex, cadence: str) -> pd.Series:
    """Each session -> the decision session whose decision it holds."""
    s = pd.Series(sessions, index=sessions)
    if cadence == "month":
        return s.groupby(s.dt.to_period("M")).transform("first")
    if cadence == "5 sessions":
        return pd.Series(block_anchors(s, BLOCK_SESSIONS).to_numpy(), index=sessions)
    raise ValueError(f"unknown cadence {cadence!r}")


def decisions(sessions: pd.DatetimeIndex, sigma: pd.Series) -> pd.DataFrame:
    """One row per (cadence, decision session) of the sessions from ``SIGNAL_START``: the
    as-of session d, sigma(d), the trailing window's values, each q's threshold and whether the
    book follows the model."""
    known = sigma.dropna()
    rows = []
    for cadence in CADENCES:
        held = decision_sessions(sessions, cadence)
        for t in held[held.index >= SIGNAL_START].unique():
            i = sessions.get_loc(t)
            if i == 0:  # sessions[-1] would silently read the last session instead
                raise ValueError(f"{t.date()}: no session before it to decide on")
            d = sessions[i - 1]
            since = d - pd.DateOffset(months=LOOKBACK_MONTHS)
            window = known[(known.index > since) & (known.index <= d)]
            row = {
                "cadence": cadence,
                "decision_session": t,
                "as_of": d,
                "sigma": float(sigma[d]),
                "n_window": len(window),
                "window_first": window.index[0],
                "window_last": window.index[-1],
            }
            for q in QS:
                row[f"threshold_q{q}"] = float(np.percentile(window.to_numpy(), q))
                row[f"model_q{q}"] = bool(row["sigma"] > row[f"threshold_q{q}"])
            rows.append(row)
    return pd.DataFrame(rows)


def states(sessions: pd.DatetimeIndex, dec: pd.DataFrame) -> pd.DataFrame:
    """Session (from ``SIGNAL_START``) x configuration: True on the sessions in the model."""
    days = sessions[sessions >= SIGNAL_START]
    out = {}
    for name, (q, cadence) in GRID.items():
        model = dec[dec["cadence"] == cadence].set_index("decision_session")[f"model_q{q}"]
        out[name] = model.loc[decision_sessions(sessions, cadence).loc[days]].to_numpy()
    return pd.DataFrame(out, index=days.rename("session"))


def look_ahead_failures(sessions: pd.DatetimeIndex, dec: pd.DataFrame) -> list[str]:
    """Each decision must read sigma only up to the session before it, and each session hold a
    decision taken at or before it."""
    bad = [
        f"{r.cadence} {r.decision_session.date()}: reads {r.window_last.date()}"
        for r in dec.itertuples()
        if not (r.window_last == r.as_of < r.decision_session)
    ]
    days = sessions[sessions >= SIGNAL_START]
    for cadence in CADENCES:
        held = decision_sessions(sessions, cadence).loc[days]
        if (held > held.index).any():
            bad.append(f"{cadence}: a session holds a later decision")
    return bad


def sleeve_of(st: pd.DataFrame, name: str, window) -> list[pd.Timestamp]:
    """The VOO sessions of configuration ``name`` (none for the baseline) inside ``window``."""
    if name == BASELINE:
        return []
    days = st.loc[pd.Timestamp(window[0]) : pd.Timestamp(window[1]), name]
    return list(days.index[~days.to_numpy()])


def test_windows(folds: list[str]) -> dict[str, list[str]]:
    """Each fold's test month, [first, last] session (every run here has the same folds)."""
    return {f: fold_meta(METHODS[LINEAR], f)["test"] for f in folds}


def plan_sleeve(st: pd.DataFrame, plan: dict[str, str], windows: dict) -> list[pd.Timestamp]:
    """The VOO sessions of a test path that deploys configuration ``plan[f]`` over each fold
    f's test month (``windows``: ``test_windows``)."""
    return [s for f, name in plan.items() for s in sleeve_of(st, name, windows[f])]


# ---------------------------------------------------------------- workers


@cache
def extended_panel(run: str) -> pd.DataFrame:
    """The run's panel plus VOO's K = 390 rows (module docstring, 2)."""
    _, cfg = load_run(run)
    _, panel, _ = panel_for(cfg)
    if (panel["symbol"] == BENCHMARK).any():
        raise ValueError(f"{run}: the panel already prices {BENCHMARK}")
    bars, divs = load_bars(DATA, [BENCHMARK]), load_dividends(DATA, [BENCHMARK])
    voo = build_panel(bars, cfg.K, cfg.hold_overnight, divs)
    return pd.concat([panel, voo], ignore_index=True)


def voo_trader() -> TraderConfig:
    """Buy-and-hold VOO's own trader, the VOO sleeve's (module docstring, 2)."""
    return load_run(METHODS[VOO_LABEL])[1].trader


def switched(preds: pd.DataFrame, sleeve: list[pd.Timestamp]) -> tuple[pd.DataFrame, dict]:
    """(``preds`` with every ``sleeve`` session's rows replaced by VOO's, the sleeve's
    traders: ``voo_trader``)."""
    voo = pd.DataFrame(
        {"period": pd.DatetimeIndex(sleeve), "symbol": BENCHMARK, "prediction": VOO_PREDICTION}
    )
    kept = preds[~preds["period"].isin(set(sleeve))]
    return pd.concat([kept, voo], ignore_index=True), dict.fromkeys(sleeve, voo_trader())


def retrade_switch_val(run: str, fold: str, preds: pd.DataFrame, sleeve: list[pd.Timestamp]):
    """``retrade_val`` of the fold's validation account holding VOO on the ``sleeve`` sessions
    and the model's book of ``preds`` (its validation predictions) on the rest."""
    p, traders = switched(preds, sleeve)
    return retrade_val(run, fold, predictions=p, panel=extended_panel(run), traders=traders)


def retrade_switch_test(run: str, sleeve: list[pd.Timestamp]):
    """``retrade_test`` of the run's test path holding VOO on the ``sleeve`` sessions and the
    model's book on the rest."""
    p, traders = switched(test_predictions(run), sleeve)
    return retrade_test(run, predictions=p, panel=extended_panel(run), traders=traders)


def _val_chunk(task: tuple[str, str, list[str], pd.DataFrame]) -> list[dict]:
    """Every candidate's validation account of ``folds`` (``st``: ``states``)."""
    label, run, folds, st = task
    rows = []
    for fold in folds:
        window = fold_meta(run, fold)["val"]
        preds = val_predictions(run, fold)
        for name, (q, cadence) in CANDIDATES.items():
            sleeve = sleeve_of(st, name, window)
            book, _, _, m = retrade_switch_val(run, fold, preds, sleeve)
            in_model = ~book["period"].isin(set(sleeve)) if len(book) else np.nan
            rows.append(
                {
                    "model": label,
                    "fold": fold,
                    "config": name,
                    "q": q,
                    "cadence": cadence,
                    "val_net_sharpe": val_net_sharpe(m),
                    "share_days_in_model": float(np.mean(in_model)),
                    "n_days": m.get("n_days", 0),
                }
            )
    return rows


def _test_task(task: tuple[str, str, str, dict, list[pd.Timestamp]]) -> dict:
    """One test path holding VOO on the ``sleeve`` sessions and the model's book on the rest."""
    label, run, path, plan, sleeve = task
    book, positions, daily, m = retrade_switch_test(run, sleeve)
    in_model = ~book["period"].isin(set(sleeve))
    switch = in_model.ne(in_model.shift()) & (book.index > 0)
    by_year = summarize_by_year(book, load_run(run)[1].K, positions, benchmark(DATA), daily)
    by_year["share_days_in_model"] = by_year["year"].map(
        in_model.groupby(book["session"].dt.year).mean()
    )
    return {
        "model": label,
        "run": run,
        "path": path,
        "plan": plan,
        "metrics": m,
        "share_days_in_model": float(in_model.mean()),
        "n_switches": int(switch.sum()),
        "switch_day_costs": float((book["spread_cost"] + book["commission"])[switch].sum()),
        "by_year": by_year,
    }


# ---------------------------------------------------------------- tables


def by_year_table(tests: list[dict]) -> pd.DataFrame:
    """Each test path per calendar year; the identity checks' paths are the baseline and
    buy-and-hold VOO (both equal to their saved backtests)."""
    names = {RETRADED: BASELINE, ALWAYS_VOO: VOO_LABEL}
    cols = ["year", *BY_YEAR, "share_days_in_model"]
    rows = []
    for t in tests:
        model = VOO_LABEL if t["path"] == ALWAYS_VOO else t["model"]
        path = names.get(t["path"], t["path"])
        rows.append(t["by_year"][cols].assign(model=model, path=path))
    out = pd.concat(rows, ignore_index=True)
    return out[["model", "path", *out.columns[:-2]]]


# ---------------------------------------------------------------- main


def main() -> None:
    t0 = time.time()
    tables = out_dir("tables")
    folds = folds_of(METHODS[LINEAR])
    voo_cfg = load_run(METHODS[VOO_LABEL])[1]
    for run in VAL_MODELS.values():
        own = load_run(run)[1]
        assert folds_of(run) == folds and own.costs == voo_cfg.costs, run
        assert (own.capital, own.reinvest) == (voo_cfg.capital, voo_cfg.reinvest), run

    sessions, sigma = signal_inputs()
    dec = decisions(sessions, sigma)
    st = states(sessions, dec)
    bad = look_ahead_failures(sessions, dec)
    dec.to_csv(tables / "P1-2_decisions.csv", index=False)
    st.reset_index().to_csv(tables / "P1-2_states.csv", index=False)
    print(f"signal: {len(dec)} decisions, trailing window {dec['n_window'].min()} values or more")

    with mp.get_context("spawn").Pool(WORKERS) as pool:
        v = val_accounts(pool, _val_chunk, folds, dict.fromkeys(VAL_MODELS.values(), st))
        print(f"validation accounts done in {time.time() - t0:.0f}s", flush=True)
        bad += baseline_val_failures(v, BASELINE)
        v.to_csv(tables / "P1-2_val_folds.csv", index=False)
        spec = pd.DataFrame.from_dict(CANDIDATES, "index", columns=["q", "cadence"])
        summ, causal = choices(v, folds, CANDIDATES, BASELINE, spec)
        share = v.groupby(["model", "config"])["share_days_in_model"].mean()
        summ = summ.join(share.rename("mean_share_days_in_model"), on=["model", "config"])
        summ.to_csv(tables / "P1-2_val_summary.csv", index=False)
        causal.to_csv(tables / "P1-2_causal_choice.csv", index=False)
        print(summ.round(4).to_string(index=False))

        # -- test, once, after the choices
        windows = test_windows(folds)
        whole = test_path(METHODS[LINEAR])
        tasks = [(LINEAR, METHODS[LINEAR], ALWAYS_VOO, {}, list(st.loc[whole[0] : whole[1]].index))]
        for label, run, path, plan in test_plans(
            summ, causal, folds, BASELINE, "causal choice (7 candidates)"
        ):
            tasks.append((label, run, path, plan, plan_sleeve(st, plan, windows)))
        always_voo, *tests = pool.map(_test_task, tasks)

    voo_end, failures = voo_end_equity()
    bad += failures + retraded_failures(tests)
    diff = differing_from_saved(METHODS[VOO_LABEL], always_voo["metrics"])
    if diff:
        bad.append(f"{ALWAYS_VOO} test != {METHODS[VOO_LABEL]}'s saved metrics: {diff}")

    extra = {"share_days_in_model": 1.0, "n_switches": 0, "switch_day_costs": 0.0}
    test = test_table(tests, summ, folds, BASELINE, voo_end, extra)
    test.to_csv(tables / "P1-2_test.csv", index=False)
    by_year = by_year_table([always_voo, *tests])
    by_year.to_csv(tables / "P1-2_test_by_year.csv", index=False)
    new_rule_trials(GRID, BASELINE).to_csv(tables / "P1-2_trials.csv", index=False)
    print(test.round(4).to_string(index=False))
    print(by_year.round(3).to_string(index=False))
    print(f"test path {whole}; VOO end equity {voo_end:,.2f}; runtime {time.time() - t0:.0f}s")
    if bad:
        print("IDENTITY CHECKS FAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every identity check passed")


if __name__ == "__main__":
    main()
