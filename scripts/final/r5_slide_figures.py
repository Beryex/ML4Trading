"""R5: the slide figures redrawn under the team's names for the methods (``plotstyle.DISPLAY``:
the Linear-or-Hybrid pick, the Grid pick, the Vol switch), each saved with the CSV it is drawn
from (``plotstyle.save``); round 1's figures stay as they are.

    .venv/bin/python scripts/final/r5_slide_figures.py   # about 30 s, one process

F1 (figures/slides/F1_account_value.png): P0-6's F1, each $20,000 account valued every session
of the test path on a log scale, labelled with its final balance, for buy-and-hold VOO and QQQ,
weekly momentum, the Grid pick, the Vol switch and the Linear-or-Hybrid pick. The Vol switch is
P1-2's causal choice on Linear (developed): its states recomputed from the signal and its test
path re-traded through P1-2's own code (``p1_2_vol_switch.retrade_switch_test``); the others are
re-traded from their runs' saved predictions (``p0_6_figures.retraded``).
F2 (figures/slides/F2_sharpe_by_year.png): P0-6's F2, net Sharpe by calendar year, for
buy-and-hold VOO, the Linear-or-Hybrid pick and the Grid pick; 2026 is January to August.
F3 (figures/slides/F3_impact_capacity.png): P0-1's F3, the final account minus VOO's against the
number of users, from tables/P0-1_grid.csv: the Linear-or-Hybrid pick under the order rules
Base, A and B (line styles) and weekly momentum (Base), marking where the pick falls behind VOO.
F9 (figures/slides/F9_vol_switch.png): P1-2's F9 (``p1_figures.f9``) in the Vol switch's color
and name.

Checks (exit 1 if any fails): each re-traded account equals its run's saved backtest/daily.csv
and ends at its metrics.json's end equity and at the quoted balance (VOO's $51,923.77); each
by-year Sharpe equals the run's by_year.csv; the Vol switch's states equal
tables/P1-2_states.csv, its metrics tables/P1-2_test.csv and its account
tables/P1-2c_test_daily.csv, quoted as +$107,905 vs VOO and net Sharpe 1.28; F3's crossing
equals tables/P0-1_capacity.csv's (quoted ≈36 users); and every plotted number equals round 1's
table of the same figure (tables/F1_account_value.csv, F2_sharpe_by_year.csv,
F3_impact_capacity.csv, F9_vol_switch.csv; the Vol switch's line in F1 against round 1's F9).
Writes results/final/figures/slides/F*.png and results/final/tables/slides_F*.csv.
"""

from __future__ import annotations

import sys
import time

import pandas as pd
from common import (
    FINAL,
    LINEAR,
    METHODS,
    MOMENTUM,
    QQQ_LABEL,
    SELECTED_GRID,
    TEST_KEYS,
    VOO_LABEL,
    folds_of,
    out_dir,
    saved_metrics,
    saved_table,
    voo_end_equity,
)
from p0_1_impact import capacity, figure_f3
from p0_6_figures import QUOTED_END, account_value, retraded, sharpe_by_year
from p1_2_controls import CAUSAL_PATH, causal_plan, states_failures
from p1_2_vol_switch import (
    decisions,
    plan_sleeve,
    retrade_switch_test,
    signal_inputs,
    states,
    test_windows,
)
from p1_figures import f9
from plotstyle import DISPLAY, SWITCH, save, shown

#: F1's lines in drawing order (the Linear-or-Hybrid pick on top); F2's bars, top to bottom in
#: each year; F3's lines (method, order rule).
F1_LINES = [VOO_LABEL, QQQ_LABEL, MOMENTUM, SELECTED_GRID, SWITCH, FINAL]
F2_BARS = [VOO_LABEL, FINAL, SELECTED_GRID]
F3_LINES = [(FINAL, "Base"), (FINAL, "A"), (FINAL, "B"), (MOMENTUM, "Base")]
#: F1's lines re-traded from their runs (the Vol switch is re-traded through P1-2's code).
RUN_LINES = [m for m in F1_LINES if m != SWITCH]
#: The Vol switch as P1-2 quotes it: $ vs VOO (whole dollars) and net Sharpe (two decimals).
QUOTED_SWITCH = (107_905, 1.28)
#: The users at which the Linear-or-Hybrid pick (Base) falls behind VOO, as P0-1 quotes it.
QUOTED_CROSS = 36
#: Round 1's name of the Vol switch's line in F9's table.
ROUND1_SWITCH = "Switch (causal choice)"


def same(a: pd.Series, b: pd.Series) -> bool:
    """The same values in the same order (NaN equal to NaN), whatever the index."""
    return a.reset_index(drop=True).equals(b.reset_index(drop=True))


def vol_switch() -> tuple[tuple, list[str]]:
    """((book, positions, daily, metrics), failures) of the Vol switch's test path: P1-2's causal
    choice on Linear (developed), its states recomputed from the signal, re-traded through P1-2's
    own code; a failure where its states, metrics or account values differ from P1-2's saved
    tables."""
    sessions, sigma = signal_inputs()
    st = states(sessions, decisions(sessions, sigma))
    bad = states_failures(st)
    run = METHODS[LINEAR]
    sleeve = plan_sleeve(st, causal_plan(LINEAR), test_windows(folds_of(run)))
    book, positions, daily, m = retrade_switch_test(run, sleeve)
    row = saved_table("P1-2_test.csv").set_index(["model", "path"]).loc[(LINEAR, CAUSAL_PATH)]
    if diff := [k for k in TEST_KEYS if m[k] != row[k]]:
        bad.append(f"Vol switch: metrics differ from P1-2_test.csv: {diff}")
    saved = saved_table("P1-2c_test_daily.csv", parse_dates=["session"])
    saved = saved[(saved["model"] == LINEAR) & (saved["path"] == CAUSAL_PATH)]
    if not same(daily["session"], saved["session"]) or not same(daily["equity"], saved["equity"]):
        bad.append("Vol switch: account value differs from P1-2c_test_daily.csv")
    return (book, positions, daily, m), bad


def end_failures(daily: dict[str, pd.DataFrame]) -> list[str]:
    """Each re-traded account's end against its run's saved end equity and the quoted
    balance."""
    bad = []
    for m in RUN_LINES:
        end = daily[m]["equity"].iloc[-1]
        if end != saved_metrics(METHODS[m])["end_equity"] or round(end) != QUOTED_END[m]:
            bad.append(f"{m}: end equity {end:,.2f} != saved / quoted {QUOTED_END[m]:,}")
    return bad


def f3(path) -> tuple[pd.DataFrame, list[str]]:
    """F3 from P0-1's grid: (the rows it draws, failures where its crossing differs from
    P0-1_capacity.csv's or the quoted one)."""
    grid = saved_table("P0-1_grid.csv")
    test = grid.dropna(subset=["end_equity"])  # the rows with a test path
    names = {m: shown(m) for m, _ in F3_LINES}
    pick = test[test["method"] == FINAL]
    start, end = pick["start"].unique().item(), pick["end"].unique().item()
    fig, data = figure_f3(
        test,
        rf"Impact capacity: \$20,000 accounts, test {start} to {end}",
        "Final account minus VOO's at the same number of users, after costs and the price"
        " impact of everyone's orders",
        F3_LINES,
        names,
    )
    save(fig, path, data.assign(method=data["method"].map(names)))
    base = test[(test["method"] == FINAL) & (test["rule"] == "Base") & (test["users"] >= 1)]
    cross, _ = capacity(base["users"], base["usd_vs_voo"])
    cap = saved_table("P0-1_capacity.csv").set_index(["scenario", "method", "rule"])
    print(f"F3: {shown(FINAL)} (Base) falls behind VOO at {cross:.2f} users")
    bad = []
    if cross != cap.loc[("main", FINAL, "Base"), "usd_capacity_users_value"]:
        bad.append(f"F3 crossing {cross} != P0-1_capacity.csv's")
    if round(cross) != QUOTED_CROSS:
        bad.append(f"F3 crossing {cross:.2f} != quoted ≈{QUOTED_CROSS}")
    return data, bad


def round_one_failures(f3_data: pd.DataFrame) -> list[str]:
    """Every plotted number against round 1's table of the same figure (module docstring)."""
    f1, f1_old = saved_table("slides_F1_account_value.csv"), saved_table("F1_account_value.csv")
    f2, f2_old = saved_table("slides_F2_sharpe_by_year.csv"), saved_table("F2_sharpe_by_year.csv")
    f9_new = saved_table("slides_F9_vol_switch.csv")
    f9_old = saved_table("F9_vol_switch.csv").rename(columns={ROUND1_SWITCH: shown(SWITCH)})
    f3_old = saved_table("F3_impact_capacity.csv")
    f3_old = f3_old.set_index(["method", "rule"]).loc[F3_LINES].reset_index()
    pairs = [("F1 session", f1["session"], f1_old["session"])]
    pairs += [(f"F1 {m}", f1[shown(m)], f1_old[m]) for m in RUN_LINES]
    pairs.append(("F1 Vol switch's sessions", f1["session"], f9_old["session"]))
    pairs.append(("F1 Vol switch", f1[shown(SWITCH)], f9_old[shown(SWITCH)]))
    pairs += [(f"F2 {c}", f2[c], f2_old[c]) for c in ("year", "full_year", "year_label")]
    pairs += [(f"F2 {m}", f2[shown(m)], f2_old[m]) for m in F2_BARS if m in f2_old]
    pairs += [(f"F3 {c}", f3_data[c], f3_old[c]) for c in f3_old.columns]
    bad = [f"{name} differs from round 1" for name, new, old in pairs if not same(new, old)]
    if not f9_new.equals(f9_old):
        bad.append("F9 differs from round 1 (but for the Vol switch's name)")
    print(f"round 1: {len(pairs) + 1} comparisons")
    return bad


def main() -> None:
    t0 = time.time()
    slides = out_dir("figures", "slides")
    daily, by_year, bad = retraded(RUN_LINES, F2_BARS)
    voo_end, failures = voo_end_equity()
    bad += failures + end_failures(daily)
    (_, _, daily[SWITCH], m), failures = vol_switch()
    bad += failures
    usd = m["end_equity"] - voo_end
    print(
        f"{shown(SWITCH)}: end {m['end_equity']:,.2f}, {usd:+,.2f} vs VOO, net Sharpe"
        f" {m['net_sharpe']:.4f}"
    )
    if (round(usd), round(m["net_sharpe"], 2)) != QUOTED_SWITCH:
        bad.append(f"Vol switch: ({usd:+,.2f}, {m['net_sharpe']:.4f}) != quoted {QUOTED_SWITCH}")

    # room above the Vol switch's end label, nudged up off the pick's
    account_value(daily, slides / "F1_account_value.png", F1_LINES, DISPLAY, (9_000, 200_000))
    sharpe_by_year(by_year, daily[VOO_LABEL], slides / "F2_sharpe_by_year.png", F2_BARS, DISPLAY)
    f3_data, failures = f3(slides / "F3_impact_capacity.png")
    bad += failures
    f9(slides / "F9_vol_switch.png")
    bad += round_one_failures(f3_data)
    print(
        pd.DataFrame({shown(m): by_year[m].set_index("year")["net_sharpe"] for m in F2_BARS})
        .round(2)
        .to_string()
    )
    print(f"runtime {time.time() - t0:.0f}s; figures in {slides}")
    if bad:
        print("DIFFERS:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every plotted number equals the saved backtests, P1-2's and P0-1's tables and round 1")


if __name__ == "__main__":
    main()
