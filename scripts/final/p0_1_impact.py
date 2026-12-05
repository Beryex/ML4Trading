"""P0-1: square-root price impact when N users follow the same recommendations, and two
impact-aware order rules, re-traded from the saved predictions (no retraining).

    .venv/bin/python scripts/final/p0_1_impact.py [--workers 4]

Impact (``ml4trading.impact``): an order in stock i at the open of t moves its fill by
I = Y x sigma x sqrt(Q / ADV) of the price (Tóth et al. 2011; Almgren et al. 2005), Q = N x the
order x $20,000 / V(t), the N users each holding a $20,000 account traded like the simulated
one. Rules: Base (today's order rule; impact only moves the fills), A (``impact_aware``: the
cost gate and the sizing friction count the planned orders' impact), B (``participation_cap``
0.1%: every order is scaled down until Q <= 0.1% of ADV).

Grid. Test path: Base for the six reported methods, A and B for the three learned ones, at
N in TEST_N. Validation (each fold's saved validation predictions, traded from flat as train.py
scores them): Linear and Hybrid (developed), Base / A / B, at N in VAL_N. Sensitivity (test):
S1 Y in {0.5, 2} and S2 compounding (Q = N x the order), the final model Base and A and VOO.

Checks (exit 1 if any fails): with no liquidity inputs and at N = 0 with them, every rule
reproduces each run's saved backtest/metrics.json for every key; at N = 0 the Base validation
Sharpe equals each fold's recorded one, and A and B equal Base.

Writes results/final/tables/P0-1_grid.csv, P0-1_sensitivity.csv, P0-1_capacity.csv,
P0-1_val_folds.csv, results/final/figures/F3_impact_capacity.png (its CSV beside it) and the
liquidity inputs to runs/final/p0_1/liquidity.parquet. Prints the runtime.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from common import (
    CAUSAL,
    DATA,
    FINAL,
    HYBRID,
    LINEAR,
    METHODS,
    MOMENTUM,
    QQQ_LABEL,
    ROOT,
    VAL_MODELS,
    VOO_LABEL,
    differing_from_saved,
    folds_of,
    load_run,
    orders_sent,
    out_dir,
    recorded_val_sharpe,
    retrade_test,
    retrade_val,
    val_net_sharpe,
    with_costs,
    with_trader,
)

from ml4trading.book import IMPACT_COUNTS
from ml4trading.config import CostConfig
from ml4trading.data import all_symbols
from ml4trading.impact import load_liquidity

TEST_N = [0, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000]
VAL_N = [0, 10, 100, 1000, 10000]
ACCOUNT = CostConfig.impact_account  # each user's account: the impact model's default
PARTICIPATION = 0.001
BASE_METHODS = [FINAL, CAUSAL, LINEAR, MOMENTUM, VOO_LABEL, QQQ_LABEL]
RULE_METHODS = [FINAL, CAUSAL, LINEAR]
RULES = ["Base", "A", "B"]
#: The grid's row order: the learned methods, then the baselines.
METHOD_ORDER = [FINAL, CAUSAL, LINEAR, HYBRID, MOMENTUM, VOO_LABEL, QQQ_LABEL]
#: scenario -> (Y, compounding); "main" is the user grid.
SCENARIOS = {
    "main": (1.0, False),
    "S1 Y=0.5": (0.5, False),
    "S1 Y=2": (2.0, False),
    "S2 compounding": (1.0, True),
}
LIQ_PATH = ROOT / "runs" / "final" / "p0_1" / "liquidity.parquet"
#: Figure F3's lines (method, rule) in drawing order, their legend names and their CSV columns.
F3_LINES = [
    (FINAL, "Base"),
    (FINAL, "A"),
    (FINAL, "B"),
    (CAUSAL, "Base"),
    (CAUSAL, "A"),
    (MOMENTUM, "Base"),
]
F3_NAME = {FINAL: "Final model", CAUSAL: "Causal recipe choice", MOMENTUM: "Weekly momentum"}
RULE_NAME = {"Base": "Base", "A": "A, impact-aware", "B": "B, 0.1% ADV cap"}
F3_COLUMNS = ["method", "rule", "users", "aum", "usd_vs_voo"]

_LIQ: pd.DataFrame | None = None


def _init(path: str) -> None:
    global _LIQ
    _LIQ = pd.read_parquet(path)


def configure(cfg, rule: str, n: float, y: float = 1.0, compounding: bool = False):
    """``cfg`` with N = ``n`` users, Y = ``y`` and ``compounding``, under order rule ``rule``
    (Base, A or B)."""
    cfg = with_costs(
        cfg, impact_users=float(n), impact_coef=float(y), impact_compounding=compounding
    )
    if rule == "A":
        cfg = with_trader(cfg, impact_aware=True)
    elif rule == "B":
        cfg = with_trader(cfg, participation_cap=PARTICIPATION)
    return cfg


def _counts(book: pd.DataFrame) -> dict:
    """The book's impact tallies summed over its periods (0 for an empty book)."""
    if book.empty:
        return dict.fromkeys(IMPACT_COUNTS, 0)
    return {c: int(book[c].sum()) for c in IMPACT_COUNTS}


def test_task(task: tuple) -> dict:
    """One test-path re-trade: (scenario, method, rule, N); scenario "default" re-trades the
    run's own config with no liquidity inputs."""
    scenario, label, rule, n = task
    run = METHODS[label]
    if scenario == "default":
        book, pos, daily, m = retrade_test(run)
    else:
        y, comp = SCENARIOS[scenario]
        cfg = configure(load_run(run)[1], rule, n, y, comp)
        book, pos, daily, m = retrade_test(run, cfg, liquidity=_LIQ)
    traded = book.groupby("session")["traded_notional"].sum()
    d = daily.set_index("session")
    turnover = traded.reindex(d.index).fillna(0.0) / d["equity_before"]
    row = {
        "scenario": scenario,
        "method": label,
        "rule": rule,
        "users": n,
        "start": m["start"],
        "end": m["end"],
        "end_equity": m["end_equity"],
        "net_sharpe": m["net_sharpe"],
        "max_drawdown": m["max_drawdown"],
        "impact_paid": m["total_impact"],
        "other_costs": m["total_spread_cost"] + m["total_commission"] + m["total_borrow"],
        "n_trades": m["n_trades"],
        "mean_daily_turnover": float(turnover.mean()),
        # after rule B; the book's "orders" are rule B's, before it
        "orders_sent": int(orders_sent(pos).sum()),
        **_counts(book),
    }
    if n == 0 and scenario in ("default", "main"):
        row["keys_differing_from_saved"] = ",".join(differing_from_saved(run, m))
    return row


def val_task(task: tuple) -> dict:
    """One fold's validation account: (method, rule, N, fold)."""
    label, rule, n, fold = task
    run = VAL_MODELS[label]
    _, own = load_run(run)
    book, *_, m = retrade_val(run, fold, configure(own, rule, n), liquidity=_LIQ)
    return {
        "method": label,
        "rule": rule,
        "users": n,
        "fold": fold,
        "net_sharpe": val_net_sharpe(m),
        "recorded_net_sharpe": recorded_val_sharpe(run, fold),
        **_counts(book),
    }


def rule_share(frame: pd.DataFrame) -> pd.Series:
    """Rule A: names dropped by the impact / names passing the plain gate; rule B: orders
    scaled down / orders; NaN for Base."""
    a = frame["gate_dropped"] / frame["gate_passed"].where(frame["gate_passed"] > 0)
    b = frame["orders_capped"] / frame["orders"].where(frame["orders"] > 0)
    return pd.Series(
        np.where(frame["rule"] == "A", a, np.where(frame["rule"] == "B", b, np.nan)),
        index=frame.index,
    )


def capacity(ns, values) -> tuple[float, bool]:
    """(the largest N, interpolated linearly in log N, before ``values`` first turns negative
    going up the grid ``ns`` -- NaN when it starts negative, infinite when it never turns --;
    whether it turns non-negative again later). Grid N >= 1."""
    ns, v = np.asarray(ns, dtype=float), np.asarray(values, dtype=float)
    if v[0] < 0:
        return math.nan, bool((v >= 0).any())
    below = np.flatnonzero(v < 0)
    if not below.size:
        return math.inf, False
    j = below[0]
    a, b = math.log10(ns[j - 1]), math.log10(ns[j])
    x = 10 ** (a + (b - a) * v[j - 1] / (v[j - 1] - v[j]))
    return x, bool((v[j:] >= 0).any())


def capacity_labels(users: float, ns) -> tuple[str, str]:
    """(users, AUM) labels of a ``capacity`` on the grid ``ns``: below its first N, at or above
    its last, or the interpolated value."""
    ns = np.asarray(ns, dtype=float)
    if math.isnan(users):
        return f"<{ns[0]:,.0f}", f"<${ns[0] * ACCOUNT:,.0f}"
    if math.isinf(users):
        return f"≥{ns[-1]:,.0f}", f"≥${ns[-1] * ACCOUNT:,.0f}"
    return f"{users:,.0f}", f"${users * ACCOUNT:,.0f}"


def capacity_table(test: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (scen, label, rule), g in test.groupby(["scenario", "method", "rule"], sort=False):
        if label == VOO_LABEL:
            continue
        n0 = g[g["users"] == 0]
        g = g[g["users"] >= 1].sort_values("users")
        row = {"scenario": scen, "method": label, "rule": rule}
        for key, col in (("usd", "usd_vs_voo"), ("sharpe", "sharpe_vs_voo")):
            x, back = capacity(g["users"], g[col])
            row[f"{key}_capacity_users"], row[f"{key}_capacity_aum"] = capacity_labels(
                x, g["users"]
            )
            row[f"{key}_capacity_users_value"] = x
            row[f"{key}_holds_at_n0"] = bool((n0[col] >= 0).all()) if len(n0) else None
            row[f"{key}_turns_back_above_later"] = back
        rows.append(row)
    return pd.DataFrame(rows)


def with_voo(test: pd.DataFrame) -> pd.DataFrame:
    voo = test[(test["method"] == VOO_LABEL) & (test["rule"] == "Base")]
    voo = voo.set_index(["scenario", "users"])[["end_equity", "net_sharpe"]]
    key = pd.MultiIndex.from_frame(test[["scenario", "users"]])
    test = test.copy()
    test["voo_end_equity"] = voo["end_equity"].reindex(key).to_numpy()
    test["voo_net_sharpe"] = voo["net_sharpe"].reindex(key).to_numpy()
    test["usd_vs_voo"] = test["end_equity"] - test["voo_end_equity"]
    test["sharpe_vs_voo"] = test["net_sharpe"] - test["voo_net_sharpe"]
    test["aum"] = test["users"] * ACCOUNT
    test["rule_share"] = rule_share(test)
    return test


def figure_f3(main: pd.DataFrame, title: str, subtitle: str, lines=F3_LINES, names=F3_NAME):
    """(figure, the rows it draws) of F3: each (method, rule) of ``lines`` from the user grid's
    test rows ``main``, named by ``names``; the first method's Base marks where it falls behind
    VOO."""
    # imported here, not at the top: the spawned workers import this module and never draw
    from plotstyle import COLOR, RULE_STYLE, TEXT, TEXT_2, figure

    fig, ax = figure(title, subtitle)
    ax.set_xscale("log")
    ax.axhline(0.0, color=TEXT_2, linewidth=1.2)
    data = []
    for label, rule in lines:
        g = main[(main["method"] == label) & (main["rule"] == rule)].sort_values("users")
        data.append(g[F3_COLUMNS].assign(plotted=g["users"] >= 1))
        g = g[g["users"] >= 1]
        ax.plot(
            g["users"],
            g["usd_vs_voo"] / 1e3,
            color=COLOR[label],
            linestyle=RULE_STYLE[rule],
            marker="o",
            markersize=6,
            label=f"{names[label]} ({RULE_NAME[rule]})",
        )
    # the legend, not end labels: the rules differ by line style, which only a legend shows
    ax.legend(loc="upper right", frameon=False, handlelength=3.2)
    first = lines[0][0]
    g = main[(main["method"] == first) & (main["rule"] == "Base") & (main["users"] >= 1)]
    g = g.sort_values("users")
    cross, _ = capacity(g["users"], g["usd_vs_voo"])
    if 1 <= cross < math.inf:
        ax.annotate(
            f"{names[first]} (Base) falls behind VOO\nat ≈{cross:.0f} users "
            rf"(\${cross * ACCOUNT / 1e6:.2f}M AUM)",
            xy=(cross, 0.0),
            xytext=(cross * 3.0, 30.0),
            fontsize=13,
            color=TEXT,
            arrowprops={"arrowstyle": "->", "color": TEXT_2},
        )
    ticks = [1, 10, 100, 1000, 10000]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:,}\n(\\${t * ACCOUNT / 1e6:g}M)" for t in ticks])
    ax.set_xlim(0.8, 10000 * 1.5)
    ax.set_xlabel("Users following the recommendations (AUM)")
    ax.set_ylabel(r"\$ vs VOO at the same number of users (thousands)")
    return fig, pd.concat(data)


def test_tasks(test_n: list) -> list[tuple]:
    """(scenario, method, rule, N) of every test-path re-trade (module docstring, Grid)."""
    tasks = [("default", label, "Base", 0) for label in BASE_METHODS]
    tasks += [("main", label, "Base", n) for label in BASE_METHODS for n in test_n]
    tasks += [("main", label, r, n) for label in RULE_METHODS for r in "AB" for n in test_n]
    for scen in [s for s in SCENARIOS if s != "main"]:
        tasks += [(scen, FINAL, r, n) for r in ("Base", "A") for n in test_n]
        tasks += [(scen, VOO_LABEL, "Base", n) for n in test_n]
    return tasks


def val_tasks(val_n: list, n_folds: int | None) -> list[tuple]:
    """(method, rule, N, fold) of every validation account, the first ``n_folds`` folds."""
    return [
        (label, r, n, f)
        for label, run in VAL_MODELS.items()
        for r in RULES
        for n in val_n
        for f in folds_of(run)[:n_folds]
    ]


def identity_failures(test: pd.DataFrame, val: pd.DataFrame) -> list[str]:
    """The module docstring's checks: at N = 0 every test re-trade reproduces its run's saved
    metrics, and each fold's Base validation Sharpe its recorded one, with A and B equal to
    Base."""
    bad = []
    ident = test[test["users"] == 0].dropna(subset=["keys_differing_from_saved"])
    for r in ident.itertuples(index=False):
        if r.keys_differing_from_saved:
            bad.append(f"{r.scenario} {r.method} {r.rule}: {r.keys_differing_from_saved}")
    v0 = val[val["users"] == 0].pivot_table(
        index=["method", "fold"], columns="rule", values="net_sharpe"
    )
    rec = val[(val["users"] == 0) & (val["rule"] == "Base")].set_index(["method", "fold"])
    for key, r in v0.iterrows():
        want = rec.loc[key, "recorded_net_sharpe"]
        if not (r["Base"] == want and r["A"] == r["Base"] and r["B"] == r["Base"]):
            bad.append(f"val {key}: Base {r['Base']} A {r['A']} B {r['B']} recorded {want}")
    print(f"identity checks: {len(ident)} test runs, {len(v0)} validation folds")
    return bad


def grid_table(test: pd.DataFrame, val: pd.DataFrame) -> pd.DataFrame:
    """The main scenario's test rows beside the validation accounts of the same (method, rule,
    N): their fold count, mean net Sharpe and summed tallies, rows in METHOD_ORDER."""
    vsum = (
        val.groupby(["method", "rule", "users"], sort=False)
        .agg(
            val_folds=("fold", "size"),
            val_mean_net_sharpe=("net_sharpe", "mean"),
            **{f"val_{c}": (c, "sum") for c in IMPACT_COUNTS},
        )
        .reset_index()
    )
    vsum["val_rule_share"] = rule_share(vsum.rename(columns=lambda c: c.removeprefix("val_")))
    main_t = test[test["scenario"] == "main"].drop(columns="scenario")
    grid = vsum.merge(main_t, on=["method", "rule", "users"], how="outer")
    order = {m: i for i, m in enumerate(METHOD_ORDER)}
    return grid.sort_values(
        ["method", "rule", "users"], key=lambda s: s.map(order) if s.name == "method" else s
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="N in {0, 1, 10} on test and {0, 10} on validation, two folds: a dry run",
    )
    args = ap.parse_args()
    test_n, val_n = ([0, 1, 10], [0, 10]) if args.smoke else (TEST_N, VAL_N)
    t0 = time.time()
    LIQ_PATH.parent.mkdir(parents=True, exist_ok=True)
    liq = load_liquidity(DATA, all_symbols(DATA))
    liq.to_parquet(LIQ_PATH, index=False)
    print(f"liquidity inputs: {len(liq):,} rows, {time.time() - t0:.0f}s", flush=True)

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(args.workers, ctx, initializer=_init, initargs=(str(LIQ_PATH),)) as ex:
        test = pd.DataFrame(list(ex.map(test_task, test_tasks(test_n), chunksize=2)))
        print(f"test path: {len(test)} re-trades, {time.time() - t0:.0f}s", flush=True)
        vtasks = val_tasks(val_n, 2 if args.smoke else None)
        val = pd.DataFrame(list(ex.map(val_task, vtasks, chunksize=16)))
        print(f"validation: {len(val)} fold re-trades, {time.time() - t0:.0f}s", flush=True)

    bad = identity_failures(test, val)
    test = with_voo(test[test["scenario"] != "default"])
    grid = grid_table(test, val)
    tables = out_dir("tables")
    grid.to_csv(tables / "P0-1_grid.csv", index=False)
    sens = test[test["scenario"] != "main"]
    sens.to_csv(tables / "P0-1_sensitivity.csv", index=False)
    cap = capacity_table(test)
    cap.to_csv(tables / "P0-1_capacity.csv", index=False)
    val.to_csv(tables / "P0-1_val_folds.csv", index=False)
    first = test.iloc[0]
    fig, data = figure_f3(
        test[test["scenario"] == "main"],
        rf"Impact capacity: \$20k accounts, Y=1, {first['start']}..{first['end']}",
        r"Test-path final account minus VOO's at the same number of users (\$ thousands); "
        "impact I = Y·σ·√(Q / ADV)",
    )
    from plotstyle import save  # as figure_f3 imports it

    save(fig, out_dir("figures") / "F3_impact_capacity.png", data)

    show = ["method", "rule", "users", "val_mean_net_sharpe", "end_equity", "usd_vs_voo"]
    show += ["net_sharpe", "impact_paid", "rule_share"]
    pd.set_option("display.width", 200)
    print(grid[show].round(3).to_string(index=False))
    print(cap[cap["scenario"] == "main"].drop(columns="scenario").to_string(index=False))
    print(
        f"orders without a usable sigma / ADV: {int(test['impact_missing'].sum())} (test), "
        f"{int(val['impact_missing'].sum())} (validation)"
    )
    print(f"runtime {time.time() - t0:.0f}s")
    if bad:
        print("NOT REPRODUCED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("N = 0 reproduces every saved number exactly")


if __name__ == "__main__":
    main()
