"""R7: comprehensive results for the report's appendix, from saved outputs only (no new
backtest, no new trial).

    .venv/bin/python scripts/final/r7_results.py [--initial-ml-tables DIR]   # about 20 s

1. Main table (tables/R7_main.csv): every method of ``common.MAIN_TABLE`` under the team's names,
   then Linear (developed), Hybrid (developed) and the three-feature OLS fit (``lin3_ols``, the
   Initial ML Solution's "Three-feature linear regression (alpha_ratio 1e-6)"). Test $ vs VOO,
   net Sharpe, max drawdown, costs (spread, commission, borrow, total) and completed trades come
   from each run's saved backtest/metrics.json; the validation mean is fold.json's
   ``candidate_val_net_sharpe[chosen]`` averaged over the 80 folds. The Vol switch (P1-2's
   causal choice on Linear (developed)) comes from tables/P1-2_test.csv, its validation mean
   from tables/P1-2_val_summary.csv (Linear, q67 month).
2. Variants (tables/R7_variants.csv): every other test path RESULTS.md reports, one row each,
   copied from its section's table: P0-1 (the order rules under price impact, every number of
   users and scenario), P0-5 (borrow 3% and 5%; long-only has validation only), P1-1, P1-2,
   P1-2's controls, P1-4 (the Real-time pick's 52 configurations) and P2-2. A row that repeats a
   main-table row is checked against it and left out.
3. By year (tables/R7_by_year.csv): net Sharpe and net profit per calendar year of every
   main-table method, from each run's saved backtest/by_year.csv; the Vol switch's from
   tables/P1-2_test_by_year.csv. 2026 is January to August (``full_year`` False).
4. Subsets (tables/R7_subsets.csv) of the Linear-or-Hybrid pick, the Grid pick and the Vol switch
   on the test path, from their position rows (backtest/positions.csv; the Vol switch's re-traded
   through P1-2's own code as R5 does, ``r5_slide_figures.vol_switch``). Each row of a
   positions frame is one (period, symbol) with its gross P&L and its own costs (each order's
   spread and commission, each short's borrow), so a row's net P&L is exact and no cost is
   allocated. Every subset splits the account's rows into parts whose net P&L adds up to the
   account's (``residual`` = parts - account):
   - side: long or short (``ml4trading.diagnostics.leg_pnl``: the side a row ends on; a row that
     ends flat, the side it closed);
   - liquidity third at entry: each position (a run of rows of one name on one side, from the
     row that opens it to the row that closes it) takes the third its name was in at the open
     of the period it was opened: on that period the names with a prediction (the fold's
     universe) are ranked by trailing dollar volume, the mean of their last ``DV_SESSIONS``
     sessions' dollar volume (a session's: the sum over its 30-minute bars of close x volume)
     before that session, known before its open;
   - the top 5 names by net P&L over the path, and the other names.
   The Vol switch's VOO rows (its sleeve) are one more part of every subset; the other parts
   hold the model's names: the sessions it follows the model and its closing trades on each
   switch to VOO.

Checks (exit 1 if any fails): every main-table number equals P0-0's table, P1-2's, P1-4's and the
quoted ones (VOO $51,923.77, the Vol switch +$107,905 / 1.28); the Vol switch's re-trade equals
P1-2's states, metrics, account values and by-year table; every variant row that repeats a
main-table row equals it; every by-year Sharpe shown before equals round 1's F2, R5's slides_F2
and P1-2's by-year table; the long and short legs equal P0-5's test table; every subset
reconciles to the account's net P&L within ``RECONCILE_USD``. With ``--initial-ml-tables`` (the
Initial ML Solution's tables folder), its G1 (whole path), G1b (by year) and G4 (legs, top 5) as
well.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    CAUSAL,
    DATA,
    FINAL,
    GRID_PICK,
    HYBRID,
    LGBM_GRID,
    LIN3,
    LINEAR,
    LINEAR_GRID,
    MAIN_TABLE,
    METHODS,
    PICK,
    REAL_TIME,
    SELECTED_GRID,
    SWITCH_CONFIG,
    VOL_SWITCH,
    VOO_LABEL,
    benchmark,
    load_run,
    md_table,
    out_dir,
    recorded_val_scores,
    saved_backtest,
    saved_metrics,
    saved_table,
    test_metrics,
    test_predictions,
    voo_end_equity,
)
from p1_2_controls import ALWAYS_VOO, CAUSAL_PATH
from p1_2_vol_switch import BASELINE
from p1_4_val_vs_test import GRIDS, REPORT_COPIES
from plotstyle import shown
from r5_slide_figures import QUOTED_SWITCH, same, vol_switch

from ml4trading.config import BENCHMARK, SESSION_MINUTES
from ml4trading.data import load_bars
from ml4trading.diagnostics import leg_pnl
from ml4trading.metrics import summarize_by_year
from ml4trading.periods import period_keys

OLS3 = "3-feature OLS"
#: The main table's rows: the team's main table, then the two developed models and the
#: three-feature OLS fit -> run directory under RUNS (None: the Vol switch).
MAIN_ROWS = MAIN_TABLE | {LINEAR: METHODS[LINEAR], HYBRID: METHODS[HYBRID], OLS3: "lin3_ols"}
#: The Initial ML Solution's names of the runs (its G1, G1b and G4 tables).
INITIAL_ML = {
    "new/voo": "Buy-and-hold VOO",
    "new/qqq": "Buy-and-hold QQQ",
    "new/weekly_mom": "Weekly momentum",
    "lin3_ols": "Three-feature linear regression (alpha_ratio 1e-6)",
    "lin3": "Three-feature linear (per-fold grid)",
    "linear_grid": "linear, all 188 features (per-fold grid)",
    "nonlinear_grid": "nonlinear LightGBM, all 189 features (per-fold grid)",
    "sel_grid": "Validation-selected: linear vs nonlinear grids",
    "v29": "linear v29 (frozen)",
    "p3b": "nonlinear P3b hybrid (frozen)",
    "sel_final": "Validation-selected: v29 vs P3b",
}
#: The subsets' methods -> their run (None: the Vol switch).
SUBSET_METHODS = {m: MAIN_TABLE[m] for m in (PICK, GRID_PICK, VOL_SWITCH)}
DV_SESSIONS = 20  # the trailing dollar-volume window, P0-1's ADV window
THIRDS = {1: "most liquid third", 2: "middle third", 3: "least liquid third", 0: "not ranked"}
SLEEVE = "VOO sleeve"
TOP = 5
RECONCILE_USD = 1e-6
YEARS = range(2020, 2027)
COST_PARTS = {
    "spread": ["entry_spread", "exit_spread", "close_spread"],
    "commission": ["entry_commission", "exit_commission", "close_commission"],
    "borrow": ["borrow"],
    "impact": ["impact"],
}
MAIN_COLUMNS = [
    "usd_vs_voo",
    "end_equity",
    "net_sharpe",
    "max_drawdown",
    "total_spread_cost",
    "total_commission",
    "total_borrow",
    "total_costs",
    "n_trades",
]
VARIANT_COLUMNS = [
    "section",
    "source",
    "method",
    "variant",
    "scenario",
    "val_mean_net_sharpe",
    "usd_vs_voo",
    "vs_voo_end",
    "end_equity",
    "net_sharpe",
    "max_drawdown",
    "total_spread_cost",
    "total_commission",
    "total_borrow",
    "total_impact",
    "total_costs",
    "n_trades",
    "note",
]
SUBSET_COLUMNS = [
    "method",
    "subset",
    "part",
    "name_periods",
    "names",
    "gross",
    "spread",
    "commission",
    "borrow",
    "net",
    "share_of_account_net",
    "share_of_model_net",
    "share_of_positive_names_net",
    "note",
]


def differs(name: str, got: dict, want: dict, keys) -> list[str]:
    """The keys of ``keys`` whose values differ between ``got`` and ``want`` (NaN = NaN)."""
    bad = [k for k in keys if not (got[k] == want[k] or (pd.isna(got[k]) and pd.isna(want[k])))]
    return [f"{name}: {bad} differ"] if bad else []


# ---------------------------------------------------------------- pure helpers (tested)


def row_costs(positions: pd.DataFrame) -> pd.DataFrame:
    """Per position row: gross, spread, commission, borrow, impact (0 where the frame has no
    such column) and net = gross minus all four."""
    out = pd.DataFrame({"gross": positions["gross"].astype(float)}, index=positions.index)
    for part, cols in COST_PARTS.items():
        have = [c for c in cols if c in positions]
        out[part] = positions[have].astype(float).sum(axis=1) if have else 0.0
    out["net"] = out["gross"] - out[list(COST_PARTS)].sum(axis=1)
    return out


def entry_periods(positions: pd.DataFrame) -> pd.Series:
    """Each position row's entry: the period of the row that opened its position. A position is
    a run of one name's rows on one side: it opens on a row that starts flat or flips side and
    takes in every later row of the name up to the one that closes it (ends flat)."""
    p = positions.sort_values(["symbol", "period"], kind="stable")
    before = np.sign(p["prev_shares"].to_numpy(float))
    after = np.sign(p["shares"].to_numpy(float))
    opens = pd.Series((before == 0) | ((after != 0) & (after != before)), index=p.index)
    spell = opens.groupby(p["symbol"], sort=False).cumsum()
    entry = p["period"].groupby([p["symbol"], spell], sort=False).transform("first")
    return entry.reindex(positions.index)


def session_dollar_volume(bars: pd.DataFrame) -> pd.DataFrame:
    """symbol, session, dollar_volume: per session, the sum over its 30-minute bars of close x
    volume (P0-1's ADV input)."""
    frame = bars.assign(
        session=period_keys(bars["ts"], SESSION_MINUTES).to_numpy(),
        dollar_volume=bars["close"] * bars["volume"],
    )
    daily = frame.groupby(["symbol", "session"], sort=True, observed=True)["dollar_volume"]
    return daily.sum().reset_index()


def trailing_dollar_volume(daily: pd.DataFrame, sessions: int = DV_SESSIONS) -> pd.DataFrame:
    """symbol, session, dv: the mean of the symbol's ``sessions`` sessions of data before
    ``session`` (``daily``: ``session_dollar_volume``), NaN until it has that many: what is
    known before that session's open."""
    d = daily.sort_values(["symbol", "session"], kind="stable").reset_index(drop=True)
    dv = d.groupby("symbol", sort=False)["dollar_volume"].transform(
        lambda v: v.rolling(sessions).mean().shift(1)
    )
    return d[["symbol", "session"]].assign(dv=dv.to_numpy(dtype=float))


def within_day_thirds(universe: pd.DataFrame) -> pd.DataFrame:
    """``universe`` (period, symbol, dv) with ``rank`` (1 = the largest dv of its period, ties
    to the earlier symbol) and ``third``: ceil(3 x rank / n), n the period's names with a dv
    (with 100 names: ranks 1-33, 34-66, 67-100), 0 for a name without one."""
    u = universe.sort_values(["period", "symbol"], kind="stable").reset_index(drop=True)
    rank = u.groupby("period", sort=False)["dv"].rank(ascending=False, method="first")
    n = u["dv"].notna().groupby(u["period"], sort=False).transform("sum")
    third = np.ceil(3 * rank / n).fillna(0).astype(int)
    return u.assign(rank=rank, third=third)


def split(costs: pd.DataFrame, part: pd.Series, symbols: pd.Series, held: pd.Series, order):
    """Per part of ``order`` (``part``: each row's), the rows' summed gross, costs and net, the
    name-periods held after the open (``held``) and the names (``symbols``)."""
    g = costs.assign(part=part.to_numpy(), symbol=symbols.to_numpy(), held=held.to_numpy())
    out = g.groupby("part", sort=False).agg(
        name_periods=("held", "sum"),
        names=("symbol", "nunique"),
        gross=("gross", "sum"),
        spread=("spread", "sum"),
        commission=("commission", "sum"),
        borrow=("borrow", "sum"),
        net=("net", "sum"),
    )
    return out.reindex([p for p in order if p in out.index])


def top_names(net_by_name: pd.Series, k: int = TOP) -> pd.Series:
    """The ``k`` names with the largest net P&L, largest first, ties to the earlier name."""
    s = net_by_name.sort_index(kind="stable")
    return s.iloc[np.argsort(-s.to_numpy(), kind="stable")[:k]]


# ---------------------------------------------------------------- the Vol switch


def saved_switch_by_year() -> pd.DataFrame:
    """P1-2's by-year table of the Vol switch (Linear (developed), the causal path)."""
    t = saved_table("P1-2_test_by_year.csv")
    return t[(t["model"] == LINEAR) & (t["path"] == CAUSAL_PATH)]


def vol_switch_by_year() -> tuple[dict, list[str]]:
    """The Vol switch's test path re-traded as R5 does (``r5_slide_figures.vol_switch``) with its
    by-year table ({positions, metrics, by_year}), and the failures where its states, metrics,
    account values or by-year table differ from P1-2's."""
    (book, positions, daily, m), bad = vol_switch()
    k = load_run(METHODS[LINEAR])[1].K
    by_year = summarize_by_year(book, k, positions, benchmark(DATA), daily)
    saved = saved_switch_by_year()
    for col in ("year", "net_sharpe", "net_profit"):
        if not same(by_year[col], saved[col]):
            bad.append(f"Vol switch re-traded: by-year {col} differs from P1-2_test_by_year.csv")
    return {"positions": positions, "metrics": m, "by_year": by_year}, bad


# ---------------------------------------------------------------- 1. main table


#: What a run's validation mean averages, where it is not the run's own single candidate.
VAL_NOTES = {
    METHODS[FINAL]: "each fold's chosen model's score: the higher of Linear's and Hybrid's"
    " (biased up)",
    METHODS[SELECTED_GRID]: "each fold's chosen grid's score: the higher of the two grids'"
    " (biased up)",
    METHODS[CAUSAL]: "each month's deployed configuration's own fold score (it chose on running"
    " means)",
    MAIN_TABLE[LINEAR_GRID]: "each fold's best of 9 grid points",
    MAIN_TABLE[LGBM_GRID]: "each fold's best of 4 grid points",
    MAIN_TABLE[LIN3]: "each fold's best of 9 grid points",
}


def main_table(voo_end: float) -> pd.DataFrame:
    rows = []
    for label, run in MAIN_ROWS.items():
        if run is None:  # the Vol switch
            m = saved_table("P1-2_test.csv").set_index(["model", "path"]).loc[(LINEAR, CAUSAL_PATH)]
            summ = saved_table("P1-2_val_summary.csv").set_index(["model", "config"])
            val = summ.loc[(LINEAR, SWITCH_CONFIG)]
            row = {
                "method": label,
                "run": f"v29 + VOO ({CAUSAL_PATH})",
                "source": f"tables/P1-2_test.csv ({LINEAR}, {CAUSAL_PATH})",
                **{k: m[k] for k in MAIN_COLUMNS},
                "val_mean_net_sharpe": val["val_mean_net_sharpe"],
                "val_folds": int(val["n_folds"]),
                "val_note": f"P1-2_val_summary.csv, {LINEAR} {SWITCH_CONFIG}; the causal"
                f" path deployed {m['config']}",
            }
        else:
            val = recorded_val_scores(run)
            m = test_metrics(saved_metrics(run), voo_end)
            row = {
                "method": label,
                "run": run,
                "source": f"runs/report/{run}/backtest/metrics.json",
                **{k: m[k] for k in MAIN_COLUMNS},
                "val_mean_net_sharpe": float(val.mean()),
                "val_folds": len(val),
                "val_note": VAL_NOTES.get(run, ""),
            }
        rows.append(row)
    return pd.DataFrame(rows)


def main_failures(main: pd.DataFrame) -> list[str]:
    """Every main-table number against P0-0's test table, P1-4's configurations, the
    developed models' validation means in P0-0, VOO's in P1-2c and the quoted Vol switch."""
    bad = []
    by_run = main.set_index("run")
    p00 = saved_table("P0-0_test_path.csv").set_index("run")
    keys = [c for c in MAIN_COLUMNS if c != "total_costs"]  # P0-0's table has no total
    for run, r in p00.iterrows():
        bad += differs(f"main {run} vs P0-0_test_path.csv", by_run.loc[run], r, keys)
    p14 = saved_table("P1-4_configurations.csv").set_index("config")
    for config, run in P1_4_MAIN.items():
        want = p14.loc[config]
        got = by_run.loc[run]
        pairs = {
            "net_sharpe": "test_net_sharpe",
            "end_equity": "test_end_equity",
            "max_drawdown": "test_max_drawdown",
            "n_trades": "test_n_trades",
            "usd_vs_voo": "usd_vs_voo",
            "val_mean_net_sharpe": "val_mean_net_sharpe",
        }
        bad += differs(
            f"main {run} vs P1-4 {config}",
            {k: got[k] for k in pairs},
            {k: want[v] for k, v in pairs.items()},
            pairs,
        )
    val = saved_table("P0-0_val_summary.csv").set_index("model")["recorded"]
    for label in (LINEAR, HYBRID):
        if by_run.loc[METHODS[label], "val_mean_net_sharpe"] != val[label]:
            bad.append(f"main {label}: validation mean != P0-0_val_summary.csv")
    p12c = saved_table("P1-2c_val_summary.csv")
    voo_val = p12c.loc[p12c["config"] == ALWAYS_VOO, "val_mean_net_sharpe"]
    if (voo_val != by_run.loc[METHODS[VOO_LABEL], "val_mean_net_sharpe"]).any():
        bad.append("main VOO: validation mean != P1-2c's VOO alone")
    if (by_run["val_folds"] != 80).any():
        bad.append("main: a validation mean is not over 80 folds")
    sw = main.set_index("method").loc[VOL_SWITCH]
    if (round(sw["usd_vs_voo"]), round(sw["net_sharpe"], 2)) != QUOTED_SWITCH:
        bad.append(f"Vol switch {sw['usd_vs_voo']:+,.2f} / {sw['net_sharpe']:.4f} != quoted")
    return bad


# ---------------------------------------------------------------- 2. variants

#: P1-4's configurations that are main-table rows -> their run.
P1_4_MAIN = REPORT_COPIES | GRIDS
RULES = {
    "Base": "order rule Base",
    "A": "order rule A (impact-aware)",
    "B": "order rule B (0.1% ADV cap)",
}
TEST_COLUMNS = {  # a test table's columns -> the variants table's
    "net_sharpe": "net_sharpe",
    "end_equity": "end_equity",
    "usd_vs_voo": "usd_vs_voo",
    "max_drawdown": "max_drawdown",
    "total_spread_cost": "total_spread_cost",
    "total_commission": "total_commission",
    "total_borrow": "total_borrow",
    "total_costs": "total_costs",
    "n_trades": "n_trades",
}


def variant(section: str, source: str, method: str, name: str, scenario: str = "", **kw) -> dict:
    return {
        "section": section,
        "source": f"tables/{source}",
        "method": method,
        "variant": name,
        "scenario": scenario,
        **kw,
    }


def copied(r: pd.Series, columns: dict = TEST_COLUMNS) -> dict:
    return {new: r[old] for old, new in columns.items() if old in r and pd.notna(r[old])}


def p0_1_variants(main: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """P0-1's test paths with users (N >= 1; N = 0 equals the main table, checked): every
    method x order rule x N of the main scenario and of the sensitivities (S1: Y = 0.5, 2;
    S2: compounding). $ vs VOO is against VOO at the same N and scenario."""
    grid = saved_table("P0-1_grid.csv").dropna(subset=["end_equity"]).assign(scenario="main")
    sens = saved_table("P0-1_sensitivity.csv")
    rows, bad = [], []
    by_run = main.set_index("run")
    for source, frame in (("P0-1_grid.csv", grid), ("P0-1_sensitivity.csv", sens)):
        for r in frame.itertuples(index=False):
            if r.users == 0:
                got = by_run.loc[METHODS[r.method]]
                if (r.end_equity, r.net_sharpe) != (got["end_equity"], got["net_sharpe"]):
                    bad.append(f"P0-1 {r.scenario} {r.method} {r.rule} N=0 != main table")
                continue
            scen = "Y = 1" if r.scenario == "main" else r.scenario
            rows.append(
                variant(
                    "P0-1",
                    source,
                    shown(r.method),
                    RULES[r.rule],
                    f"{users_text(r.users)}, {scen}",
                    val_mean_net_sharpe=getattr(r, "val_mean_net_sharpe", np.nan),
                    usd_vs_voo=r.usd_vs_voo,
                    vs_voo_end=r.voo_end_equity,
                    end_equity=r.end_equity,
                    net_sharpe=r.net_sharpe,
                    max_drawdown=r.max_drawdown,
                    total_impact=r.impact_paid,
                    total_costs=r.impact_paid + r.other_costs,
                    n_trades=r.n_trades,
                    note="spread + commission + borrow: total_costs - total_impact",
                )
            )
    return rows, bad


def p0_5_variants(main: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """P0-5's borrow scenarios (1% is the main table, checked) and long-only (validation only:
    its test path was not run)."""
    rows, bad = [], []
    by_run = main.set_index("run")
    cols = {
        "test_net_sharpe": "net_sharpe",
        "test_end_equity": "end_equity",
        "test_usd_vs_voo": "usd_vs_voo",
        "test_max_drawdown": "max_drawdown",
        "test_total_borrow": "total_borrow",
        "val_fold_mean_net_sharpe": "val_mean_net_sharpe",
    }
    for _, r in saved_table("P0-5_borrow.csv").iterrows():
        got = copied(r, cols)
        if r["borrow_rate_annual"] == 0.01:
            bad += differs(f"P0-5 {r['model']} 1%", got, by_run.loc[METHODS[r["model"]]], got)
            continue
        rows.append(
            variant(
                "P0-5",
                "P0-5_borrow.csv",
                shown(r["model"]),
                f"borrow {r['borrow_rate_annual']:.0%} a year",
                "cost scenario (not a trial)",
                **got,
            )
        )
    paired = saved_table("P0-5_val_paired.csv").query("metric == 'net_sharpe'")
    for _, r in paired.iterrows():
        if r["mean_long_short"] != by_run.loc[METHODS[r["model"]], "val_mean_net_sharpe"]:
            bad.append(f"P0-5 {r['model']}: long-short validation mean != main table")
        rows.append(
            variant(
                "P0-5",
                "P0-5_val_paired.csv",
                shown(r["model"]),
                "long-only (BUY_LONG)",
                val_mean_net_sharpe=r["mean_long_only"],
                note="validation only: its test path was not run (P0-5, section 6)",
            )
        )
    return rows, bad


def p1_1_variants(main: pd.DataFrame) -> tuple[list[dict], list[str]]:
    rows, bad = [], []
    by_run = main.set_index("run")
    cols = TEST_COLUMNS | {"val_mean_net_sharpe": "val_mean_net_sharpe"}
    for _, r in saved_table("P1-1_test.csv").iterrows():
        got = copied(r, cols)
        if r["path"] == "baseline (as reported)":
            bad += differs(f"P1-1 {r['model']} baseline", got, by_run.loc[METHODS[r["model"]]], got)
            continue
        rows.append(
            variant(
                "P1-1",
                "P1-1_test.csv",
                shown(r["model"]),
                f"fewer stocks: {r['config']} ({r['path']})"
                if r["path"] == "best validation mean"
                else f"fewer stocks: {r['path']}",
                **got,
                note="" if r["path"] == "best validation mean" else f"deployed {r['config']}",
            )
        )
    return rows, bad


def p1_2_variants(main: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """P1-2's test paths and its controls' (the switches q67 and q80 month, the causal choice on
    Hybrid, the static mixes, the cost-free blends, the causal sequence rounded to whole months);
    the rows repeating the main table (always the model, VOO, the Vol switch) or P1-2's own
    (P1-2c's q67 month and causal choice) are checked and left out."""
    rows, bad = [], []
    by_run = main.set_index("run")
    switch = main.set_index("method").loc[VOL_SWITCH]
    vsumm, csumm = (
        saved_table(name).set_index(["model", "config"])["val_mean_net_sharpe"]
        for name in ("P1-2_val_summary.csv", "P1-2c_val_summary.csv")
    )

    def method(model: str) -> str:
        return VOL_SWITCH if model == LINEAR else f"{VOL_SWITCH} (on {model})"

    p12 = saved_table("P1-2_test.csv")
    for _, r in p12.iterrows():
        got = copied(r)
        if r["path"] == "baseline (as reported)":
            bad += differs(f"P1-2 {r['model']} baseline", got, by_run.loc[METHODS[r["model"]]], got)
            continue
        if r["model"] == LINEAR and r["path"] == CAUSAL_PATH:
            bad += differs("P1-2 Linear causal", got, switch, got)
            continue
        rows.append(
            variant(
                "P1-2",
                "P1-2_test.csv",
                method(r["model"]),
                r["path"] if r["path"] == CAUSAL_PATH else f"{r['config']} ({r['path']})",
                val_mean_net_sharpe=r["val_mean_net_sharpe"],
                **got,
                note=f"{r['share_days_in_model']:.1%} of test days in the model;"
                f" {r['n_switches']} switches"
                + ("" if r["path"] != CAUSAL_PATH else f"; deployed {r['config']}"),
            )
        )
    p12 = p12.set_index(["model", "path"])
    for _, r in saved_table("P1-2c_test.csv").iterrows():
        got = copied(r)
        model, path = r["model"], r["path"]
        if path in ("always the model (as reported)", VOO_LABEL):
            run = METHODS[VOO_LABEL if path == VOO_LABEL else model]
            bad += differs(f"P1-2c {model} {path}", got, by_run.loc[run], got)
            continue
        if path in ("switch q67 month", CAUSAL_PATH):
            p = "best validation mean" if path == "switch q67 month" else CAUSAL_PATH
            bad += differs(f"P1-2c {model} {path}", got, p12.loc[(model, p)], got)
            continue
        config = path.removeprefix("switch ")
        val = vsumm.get((model, config), csumm.get((model, path), np.nan))
        rows.append(
            variant(
                "P1-2 controls",
                "P1-2c_test.csv",
                method(model) if r["kind"] == "switch" else shown(model),
                config,
                val_mean_net_sharpe=val,
                **got,
                note=f"{r['share_in_voo']:.1%} of test days (switch) or weight (mix) in VOO",
            )
        )
    for _, r in saved_table("P1-2c_test_blend.csv").iterrows():
        rows.append(
            variant(
                "P1-2 controls",
                "P1-2c_test_blend.csv",
                shown(r["model"]),
                r["blend"].replace("frictionless", "cost-free"),
                val_mean_net_sharpe=csumm[(r["model"], r["blend"])],
                **copied(r),
                note="not a book: the two saved test paths blended daily at no cost",
            )
        )
    draws = saved_table("P1-2c_placebo_draws.csv")
    unshifted = draws[(draws["path"] == CAUSAL_PATH) & (draws["kind"] == "actual (unshifted)")]
    for _, r in unshifted.iterrows():
        rows.append(
            variant(
                "P1-2 controls",
                "P1-2c_placebo_draws.csv",
                method(r["model"]),
                "causal choice, months rounded to in or out of the model (placebo, unshifted)",
                **copied(r),
                note=f"{r['n_months_in_model']} of 80 months in the model",
            )
        )
    return rows, bad


def p1_4_variants(main: pd.DataFrame) -> tuple[list[dict], list[str]]:
    """The Real-time pick's 52 configurations on test; the four that are main-table rows are
    checked in ``main_failures`` and left out."""
    rows = []
    cols = {
        "val_mean_net_sharpe": "val_mean_net_sharpe",
        "test_net_sharpe": "net_sharpe",
        "test_end_equity": "end_equity",
        "usd_vs_voo": "usd_vs_voo",
        "test_max_drawdown": "max_drawdown",
        "test_n_trades": "n_trades",
    }
    for _, r in saved_table("P1-4_configurations.csv").iterrows():
        if r["config"] in P1_4_MAIN:
            continue
        rows.append(
            variant(
                "P1-4",
                "P1-4_configurations.csv",
                f"{shown(CAUSAL)} candidate",
                r["config"],
                **copied(r, cols),
                note=f"{r['family']}; validation rank {r['val_rank']} of 52, test Sharpe rank"
                f" {r['test_sharpe_rank']}; deployed {r['months_deployed']} months",
            )
        )
    return rows, []


def p2_2_variants(main: pd.DataFrame) -> tuple[list[dict], list[str]]:
    rows, bad = [], []
    by_run = main.set_index("run")
    for _, r in saved_table("P2-2_test_path.csv").iterrows():
        got = copied(r)
        if r["exclusion"] == "none (as reported)":
            bad += differs(
                f"P2-2 {r['model']} as reported", got, by_run.loc[METHODS[r["model"]]], got
            )
            continue
        what = "MRNA's" if r["exclusion"] == "MRNA" else f"placebo: {r['exclusion']}'s"
        rows.append(
            variant(
                "P2-2",
                "P2-2_test_path.csv",
                shown(r["model"]),
                f"refit without {what} labels of 26-27 Feb 2020",
                **got,
                note=f"{int(r['refitted_months'])} months refitted",
            )
        )
    return rows, bad


def variants_table(main: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows, bad = [], []
    for build in (
        p0_1_variants,
        p0_5_variants,
        p1_1_variants,
        p1_2_variants,
        p1_4_variants,
        p2_2_variants,
    ):
        r, b = build(main)
        rows += r
        bad += b
    out = pd.DataFrame(rows).reindex(columns=VARIANT_COLUMNS)
    voo = main.set_index("run").loc[METHODS[VOO_LABEL], "end_equity"]
    out["vs_voo_end"] = out["vs_voo_end"].fillna(voo).where(out["usd_vs_voo"].notna())
    out["n_trades"] = out["n_trades"].astype("Int64")
    return out, bad


# ---------------------------------------------------------------- 3. by year


def by_year_table(main: pd.DataFrame, switch: dict) -> pd.DataFrame:
    rows = []
    for label, run in MAIN_ROWS.items():
        if run is None:  # P1-2's table, the years' full_year from the re-trade (equal to it)
            y = saved_switch_by_year()
            y = y.assign(full_year=y["year"].map(switch["by_year"].set_index("year")["full_year"]))
            source = f"tables/P1-2_test_by_year.csv ({LINEAR}, {CAUSAL_PATH})"
            run = main.set_index("method").loc[label, "run"]
        else:
            y = pd.read_csv(saved_backtest(run, "by_year.csv"))
            source = f"runs/report/{run}/backtest/by_year.csv"
        rows.append(
            y[["year", "full_year", "net_sharpe", "net_profit"]].assign(
                method=label, run=run, source=source
            )
        )
    out = pd.concat(rows, ignore_index=True)
    return out[["method", "run", "year", "full_year", "net_sharpe", "net_profit", "source"]]


def by_year_failures(by_year: pd.DataFrame) -> list[str]:
    """Every by-year Sharpe shown before: round 1's F2, R5's slides_F2 and P1-2's by-year table
    (VOO and always the model; the Vol switch is checked on its re-trade)."""
    wide = by_year.pivot(index="year", columns="method", values="net_sharpe")
    bad = []
    pairs = {
        "F2_sharpe_by_year.csv": {VOO_LABEL: VOO_LABEL, FINAL: PICK, CAUSAL: REAL_TIME},
        "slides_F2_sharpe_by_year.csv": {VOO_LABEL: VOO_LABEL, PICK: PICK, GRID_PICK: GRID_PICK},
    }
    for name, cols in pairs.items():
        t = saved_table(name).set_index("year")
        for old, new in cols.items():
            if not t[old].equals(wide.loc[t.index, new]):
                bad.append(f"by year {new} != {name} {old}")
    p12 = saved_table("P1-2_test_by_year.csv")
    for (model, path), label in {
        (VOO_LABEL, VOO_LABEL): VOO_LABEL,
        (LINEAR, BASELINE): LINEAR,
        (HYBRID, BASELINE): HYBRID,
    }.items():
        t = p12[(p12["model"] == model) & (p12["path"] == path)].set_index("year")["net_sharpe"]
        if not t.equals(wide.loc[t.index, label].rename("net_sharpe")):
            bad.append(f"by year {label} != P1-2_test_by_year.csv")
    return bad


# ---------------------------------------------------------------- 4. subsets


def daily_dollar_volume(symbols: list[str]) -> pd.DataFrame:
    dv = trailing_dollar_volume(session_dollar_volume(load_bars(DATA, symbols)))
    return dv.assign(session=dv["session"].astype("datetime64[ns]"))


def thirds_at_entry(positions: pd.DataFrame, preds: pd.DataFrame, dv: pd.DataFrame) -> pd.Series:
    """Each position row's liquidity third at its position's entry (``within_day_thirds`` of
    the entry period's names with a prediction)."""
    uni = preds.dropna(subset=["prediction"])[["period", "symbol"]]
    uni = uni.assign(period=uni["period"].astype("datetime64[ns]"))
    uni = uni.merge(dv, left_on=["period", "symbol"], right_on=["session", "symbol"], how="left")
    ranked = within_day_thirds(uni[["period", "symbol", "dv"]])
    key = pd.MultiIndex.from_frame(ranked[["period", "symbol"]])
    third = pd.Series(ranked["third"].to_numpy(), index=key)
    entry = pd.MultiIndex.from_arrays(
        [entry_periods(positions).astype("datetime64[ns]"), positions["symbol"]]
    )
    return pd.Series(third.reindex(entry).fillna(0).astype(int).to_numpy(), index=positions.index)


def subsets(label: str, positions: pd.DataFrame, preds: pd.DataFrame, dv, account_net: float):
    """The method's subset rows (module docstring, 4) and their reconciliation failures."""
    pos = positions.reset_index(drop=True)
    costs = row_costs(pos)
    held = pos["shares"].to_numpy(float) != 0
    sleeve = (pos["symbol"] == BENCHMARK).to_numpy()
    model = ~sleeve
    model_net = float(costs.loc[model, "net"].sum())
    side = np.where(held, np.sign(pos["shares"]), np.sign(pos["prev_shares"]))
    parts = {
        "side": np.select([sleeve, side > 0, side < 0], [SLEEVE, "long", "short"], "flat"),
        "liquidity third at entry": np.where(
            sleeve, SLEEVE, thirds_at_entry(pos, preds, dv).map(THIRDS).to_numpy()
        ),
    }
    by_name = costs.loc[model, "net"].groupby(pos.loc[model, "symbol"]).sum()
    top = top_names(by_name)
    others = f"the other {len(by_name) - len(top)} names"
    parts[f"top {TOP} names"] = np.where(
        sleeve, SLEEVE, np.where(pos["symbol"].isin(top.index), f"top {TOP}", others)
    )
    orders = {
        "side": ["long", "short", "flat", SLEEVE],
        "liquidity third at entry": [*THIRDS.values(), SLEEVE],
        f"top {TOP} names": [f"top {TOP}", others, SLEEVE],
    }
    rows, bad = [], []
    positive = float(by_name[by_name > 0].sum())
    for subset, part in parts.items():
        s = split(costs, pd.Series(part), pos["symbol"], pd.Series(held), orders[subset])
        for name, r in s.iterrows():
            row = {"method": label, "subset": subset, "part": name, **r.to_dict()}
            row["share_of_account_net"] = r["net"] / account_net
            if name != SLEEVE:
                row["share_of_model_net"] = r["net"] / model_net
            if name == f"top {TOP}":
                row["share_of_positive_names_net"] = r["net"] / positive
                row["note"] = "; ".join(f"{sym} {v:+,.0f}" for sym, v in top.items())
            if name == others:
                row["note"] = (
                    f"{len(by_name)} names traded, {int((by_name > 0).sum())} with positive net"
                    f" P&L (sum ${positive:,.0f})"
                )
            rows.append(row)
        residual = float(s["net"].sum()) - account_net
        rows.append({"method": label, "subset": subset, "part": "residual", "net": residual})
        if not abs(residual) <= RECONCILE_USD:
            bad.append(f"{label} {subset}: parts - account net = {residual}")
    rows.insert(0, {"method": label, "subset": "account", "part": "net P&L", "net": account_net})
    return rows, bad


def subsets_table(switch: dict) -> tuple[pd.DataFrame, list[str]]:
    preds = {
        m: test_predictions(METHODS[LINEAR] if r is None else r) for m, r in SUBSET_METHODS.items()
    }
    symbols = sorted(set().union(*(set(p["symbol"]) for p in preds.values())))
    dv = daily_dollar_volume(symbols)
    rows, bad = [], []
    for label, run in SUBSET_METHODS.items():
        if run is None:
            pos, net = switch["positions"], switch["metrics"]["net_profit"]
        else:
            pos = pd.read_csv(saved_backtest(run, "positions.csv"), parse_dates=["period"])
            net = saved_metrics(run)["net_profit"]
        r, b = subsets(label, pos, preds[label], dv, net)
        rows += r
        bad += b
        legs = leg_pnl(pos[pos["symbol"] != BENCHMARK])
        got = pd.DataFrame(r).query("subset == 'side'").set_index("part")
        for k in ("long", "short"):
            if not math.isclose(got.loc[k, "gross"], legs[f"{k}_gross"], abs_tol=RECONCILE_USD):
                bad.append(f"{label}: {k} gross != leg_pnl")
            if not math.isclose(got.loc[k, "net"], legs[f"{k}_net"], abs_tol=RECONCILE_USD):
                bad.append(f"{label}: {k} net != leg_pnl")
    out = pd.DataFrame(rows).reindex(columns=SUBSET_COLUMNS)
    out[["name_periods", "names"]] = out[["name_periods", "names"]].astype("Int64")
    p05 = saved_table("P0-5_short_leg_test.csv").set_index("run").loc[METHODS[FINAL]]
    side = out.query("method == @PICK and subset == 'side'").set_index("part")
    for col, (part, field) in {
        "short_gross": ("short", "gross"),
        "short_net": ("short", "net"),
        "long_net": ("long", "net"),
    }.items():
        if not math.isclose(side.loc[part, field], p05[col], abs_tol=RECONCILE_USD):
            bad.append(f"{PICK} {part} {field} != P0-5_short_leg_test.csv")
    return out, bad


# ---------------------------------------------------------------- the Initial ML Solution's tables


def initial_ml_failures(d: Path, main: pd.DataFrame, by_year: pd.DataFrame, sub) -> list[str]:
    """The main table against G1, the by-year Sharpes against G1b (written to 6 significant
    digits) and the legs and the top 5 against G4."""
    bad = []
    g1 = pd.read_csv(d / "G1_whole_period_new_universe.csv", index_col=0)
    g1b = pd.read_csv(d / "G1b_sharpe_by_year_new_universe.csv", index_col=0)
    g4 = pd.read_csv(d / "G4_subsets.csv", index_col=0)
    pairs = {
        "net_sharpe": "net_sharpe",
        "spread_usd": "total_spread_cost",
        "commission_usd": "total_commission",
        "borrow_usd": "total_borrow",
        "costs_paid_usd": "total_costs",
        "completed_trades": "n_trades",
    }
    by_run = main.set_index("run")
    for run, name in INITIAL_ML.items():
        got, want = by_run.loc[run], g1.loc[name]
        m = saved_metrics(run)
        mine = {k: got[v] for k, v in pairs.items()} | {
            "net_profit_usd": m["net_profit"],
            "max_drawdown_pct": 100 * m["max_drawdown"],
        }
        bad += differs(f"main {run} vs G1", mine, want, mine)
        mine = by_year.query("run == @run").set_index("year")["net_sharpe"]
        for year in YEARS:
            if float(f"{mine[year]:.6g}") != g1b.loc[name, str(year)]:
                bad.append(f"by year {run} {year} != G1b")
    for label, run in SUBSET_METHODS.items():
        if run is None:
            continue
        col = g4[INITIAL_ML[run]]
        side = sub.query("method == @label and subset == 'side'").set_index("part")
        for k in ("long_gross", "long_net", "short_gross", "short_net"):
            part, field = k.split("_")
            if not math.isclose(side.loc[part, field], float(col[k]), abs_tol=RECONCILE_USD):
                bad.append(f"{label} {k} != G4")
        top = sub.query("method == @label and part == 'top 5'").iloc[0]
        if col["top5_names"] != " ".join(n.split()[0] for n in top["note"].split("; ")):
            bad.append(f"{label} top-5 names != G4")
        if not math.isclose(top["net"], float(col["top5_net_pnl"]), abs_tol=RECONCILE_USD):
            bad.append(f"{label} top-5 net != G4")
    return bad


# ---------------------------------------------------------------- markdown


def usd(x: float) -> str:
    if pd.isna(x):
        return ""
    return "$0" if x == 0 else f"{'+' if x > 0 else '−'}${abs(x):,.0f}"


def dollars(x: float) -> str:
    return "" if pd.isna(x) else f"${x:,.0f}".replace("$-", "−$")


def num(x: float, d: int = 3) -> str:
    return "" if pd.isna(x) else f"{x:.{d}f}".replace("-", "−")


def pct(x: float, d: int = 1) -> str:
    return "" if pd.isna(x) else f"{100 * x:.{d}f}%".replace("-", "−")


def main_md(main: pd.DataFrame) -> str:
    return md_table(
        pd.DataFrame(
            {
                "Method": main["method"],
                "Test $ vs VOO": main["usd_vs_voo"].map(usd),
                "Net Sharpe": main["net_sharpe"].map(num),
                "Max DD": main["max_drawdown"].map(pct),
                "Spread": main["total_spread_cost"].map(dollars),
                "Commission": main["total_commission"].map(dollars),
                "Borrow": main["total_borrow"].map(dollars),
                "Costs": main["total_costs"].map(dollars),
                "Trades": main["n_trades"].map(lambda n: f"{int(n):,}"),
                "Val. mean net Sharpe": main["val_mean_net_sharpe"].map(num),
            }
        )
    )


#: The variants the markdown shows of P0-1 (the rest are in the CSV): the Linear-or-Hybrid pick
#: under each order rule, main scenario, at these numbers of users.
MD_USERS = (1, 10, 100, 1_000, 10_000)


def users_text(n: int) -> str:
    return f"{n:,} user" + ("" if n == 1 else "s")


def variants_md(v: pd.DataFrame) -> str:
    """The variants table, P0-1 cut to ``MD_USERS`` for the Linear-or-Hybrid pick and P1-4 to
    the configurations the Real-time pick deployed."""
    p0_1 = {f"{users_text(n)}, Y = 1" for n in MD_USERS}
    deployed = set(saved_table("P1-4_configurations.csv").query("months_deployed > 0")["config"])
    keep = (
        ((v["section"] != "P0-1") & (v["section"] != "P1-4"))
        | ((v["section"] == "P0-1") & (v["method"] == shown(FINAL)) & v["scenario"].isin(p0_1))
        | ((v["section"] == "P1-4") & v["variant"].isin(deployed))
    )
    v = v[keep]
    return md_table(
        pd.DataFrame(
            {
                "Section": v["section"],
                "Method": v["method"],
                "Variant": v["variant"],
                "Scenario": v["scenario"].fillna(""),
                "Val. mean": v["val_mean_net_sharpe"].map(num),
                "Test $ vs VOO": v["usd_vs_voo"].map(usd),
                "Net Sharpe": v["net_sharpe"].map(num),
                "Max DD": v["max_drawdown"].map(pct),
                "Costs": v["total_costs"].map(dollars),
                "Trades": v["n_trades"].map(lambda n: "" if pd.isna(n) else f"{int(n):,}"),
            }
        )
    )


def by_year_md(by_year: pd.DataFrame) -> str:
    order = list(dict.fromkeys(by_year["method"]))
    wide = by_year.pivot(index="method", columns="year", values="net_sharpe").loc[order]
    wide = wide.map(lambda x: num(x, 2))
    wide.columns = [f"{y}" if y < 2026 else "2026 (Jan–Aug)" for y in wide.columns]
    return md_table(wide.reset_index().rename(columns={"method": "Method"}))


def subsets_md(sub: pd.DataFrame) -> str:
    """Three tables: the sides, the liquidity thirds and the top 5, one row per method."""
    get = sub.set_index(["method", "subset", "part"])
    resid = sub[sub["part"] == "residual"].set_index(["method", "subset"])["net"]
    methods = list(SUBSET_METHODS)

    def cell(m, subset, part, col="net"):
        return get[col].get((m, subset, part), np.nan)

    def net_share(m, subset, part):
        n = cell(m, subset, part)
        return (
            ""
            if pd.isna(n)
            else f"{dollars(n)} ({pct(cell(m, subset, part, 'share_of_model_net'))})"
        )

    side = pd.DataFrame(
        {
            "Method": methods,
            "Long gross": [dollars(cell(m, "side", "long", "gross")) for m in methods],
            "Long net": [net_share(m, "side", "long") for m in methods],
            "Short gross": [dollars(cell(m, "side", "short", "gross")) for m in methods],
            "Short net": [net_share(m, "side", "short") for m in methods],
            "VOO sleeve net": [dollars(cell(m, "side", SLEEVE)) for m in methods],
            "Account net": [dollars(cell(m, "account", "net P&L")) for m in methods],
            "Residual": [f"{resid[(m, 'side')]:.1e}" for m in methods],
        }
    )
    liq = "liquidity third at entry"
    thirds = list(THIRDS.values())[:3]
    held = [" / ".join(f"{cell(m, liq, t, 'name_periods'):,.0f}" for t in thirds) for m in methods]
    liquidity = pd.DataFrame(
        {
            "Method": methods,
            **{t.capitalize() + " net": [net_share(m, liq, t) for m in methods] for t in thirds},
            "Name-periods held (most / middle / least)": held,
            "VOO sleeve net": [dollars(cell(m, liq, SLEEVE)) for m in methods],
            "Residual": [f"{resid[(m, liq)]:.1e}" for m in methods],
        }
    )
    top = f"top {TOP} names"
    rows = sub[(sub["subset"] == top) & (sub["part"] == f"top {TOP}")].set_index("method")
    other = sub[(sub["subset"] == top) & sub["part"].str.startswith("the other")]
    tops = pd.DataFrame(
        {
            "Method": methods,
            "Top 5 (net P&L each)": [rows.loc[m, "note"] for m in methods],
            "Top-5 net": [dollars(rows.loc[m, "net"]) for m in methods],
            "Share of model net": [pct(rows.loc[m, "share_of_model_net"]) for m in methods],
            "Share of account net": [pct(rows.loc[m, "share_of_account_net"]) for m in methods],
            "Share of positive names' net": [
                pct(rows.loc[m, "share_of_positive_names_net"]) for m in methods
            ],
            "Names (positive)": [other.set_index("method").loc[m, "note"] for m in methods],
            "Residual": [f"{resid[(m, top)]:.1e}" for m in methods],
        }
    )
    return "\n\n".join(md_table(t) for t in (side, liquidity, tops))


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--initial-ml-tables",
        type=Path,
        help="the Initial ML Solution's tables folder (G1, G1b, G4), to check against",
    )
    args = ap.parse_args()
    t0 = time.time()
    tables = out_dir("tables")
    voo_end, bad = voo_end_equity()
    switch, failures = vol_switch_by_year()
    bad += failures
    main = main_table(voo_end)
    bad += main_failures(main)
    variants, failures = variants_table(main)
    bad += failures
    by_year = by_year_table(main, switch)
    bad += by_year_failures(by_year)
    sub, failures = subsets_table(switch)
    bad += failures
    if args.initial_ml_tables:
        bad += initial_ml_failures(args.initial_ml_tables, main, by_year, sub)
    else:
        print("no --initial-ml-tables: G1, G1b and G4 not checked")

    main.to_csv(tables / "R7_main.csv", index=False)
    variants.to_csv(tables / "R7_variants.csv", index=False)
    by_year.to_csv(tables / "R7_by_year.csv", index=False)
    sub.to_csv(tables / "R7_subsets.csv", index=False)
    print("\n## Main table\n\n" + main_md(main))
    print("\n## Variants\n\n" + variants_md(variants))
    print("\n## By year\n\n" + by_year_md(by_year))
    print("\n## Subsets\n\n" + subsets_md(sub))
    print(f"\nvariants per section: {variants.groupby('section').size().to_dict()}")
    print(f"runtime {time.time() - t0:.0f}s; tables R7_*.csv in {tables}")
    if bad:
        print("DIFFERS:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every number equals its source and every subset reconciles")


if __name__ == "__main__":
    main()
