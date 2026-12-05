"""P0-2: where "13 bp" and "12x" come from, and whether 1,000 users' impact exceeds the
predicted return when both are measured over the same names and days.

    .venv/bin/python scripts/final/p0_2_thirteen_bp.py

For Linear (developed) and the final model (Selected (developed)), over the whole test path and
over 2026-06-01..2026-08-28, from the saved test predictions re-traded at N = 0 (the reported
account) and at N = 1,000 users (P0-1's Base rule):

* name sets: ``all scored`` (every universe name-day with a prediction and a realized label:
  the Initial ML table G5's abs_pred_median), ``selected top-10`` (the trader's top 10 by
  |prediction| before the cost gate: G5's ratio rows), ``held`` (names with shares after the
  open in the N = 0 account);
* the median |predicted one-day return| in bp, pooled over name-days and as the median of the
  daily medians;
* the median of |prediction| / round-trip cost, the cost being the cost gate's threshold
  (``ml4trading.trader.cost_gate`` at the capped weights x the account's value before the open,
  as G5 computes it);
* the median impact at N = 1,000 (Y = 1, $20,000 accounts): of the actual orders the N = 1,000
  Base account sent on those name-days, and of a fresh entry of the full position (held: the
  N = 0 account's position scaled to a $20,000 account; selected: its capped weight x $20,000).

Writes results/final/tables/P0-2_definitions.csv and P0-2_g5_reproduction.csv.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
from common import (
    DATA,
    FINAL,
    LINEAR,
    METHODS,
    load_run,
    orders_sent,
    out_dir,
    panel_for,
    retrade_test,
    test_predictions,
)
from p0_1_impact import ACCOUNT, configure

from ml4trading.config import RunConfig
from ml4trading.impact import impact_rate, load_liquidity
from ml4trading.trader import apply_caps, cost_gate, decision_metric, select

MODELS = [LINEAR, FINAL]
WINDOWS = {
    "whole test path": ("2020-01-01", "2026-08-31"),
    "2026-06..08": ("2026-06-01", "2026-08-28"),
}
USERS = 1000
#: Initial ML table G5 (reports/initial_ml/tables/G5_prediction_scale_vs_cost.csv), the row
#: "linear v29 (frozen)": abs_pred_median and ratio_pred_to_gate_median.
G5_V29 = {"abs_pred_median": 0.0013317, "ratio_pred_to_gate_median": 12.2109}


def name_days(
    run: str, cfg: RunConfig, panel: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(every scored name-day, the selected top-10 with their gate and capped weight, the held
    name-days with their position as a fraction of the account) of the N = 0 account."""
    book, pos, _, _ = retrade_test(run, cfg)
    lab = panel[["period", "symbol", "y", "open_px"]]
    s = test_predictions(run).merge(lab, on=["period", "symbol"], how="left")
    s = s[np.isfinite(s["y"]) & np.isfinite(s["prediction"]) & (s["open_px"] > 0)]
    by_p = dict(tuple(s.groupby("period")))
    sel = []
    for b in book.itertuples(index=False):
        g = by_p.get(b.period)
        if g is None or b.equity_before <= 0:
            continue
        g = g.sort_values("symbol", kind="stable")
        pred, px = g["prediction"].to_numpy(float), g["open_px"].to_numpy(float)
        metric = decision_metric(pred, True, cfg.trader, cfg.costs)
        p_ = select(metric, g["symbol"].to_numpy(), cfg.trader.number_of_symbols_to_buy, "BOTH")
        if not len(p_):
            continue
        w = apply_caps(
            np.abs(metric[p_]) / np.abs(metric[p_]).sum(),
            cfg.trader.max_symbol_weight,
            cfg.trader.gross_exposure_cap,
        )
        capital = b.equity_before if cfg.reinvest else cfg.capital
        gate = cost_gate(w, px[p_], trader=cfg.trader, costs=cfg.costs, capital=capital)
        sel.append(
            pd.DataFrame(
                {
                    "period": b.period,
                    "symbol": g["symbol"].to_numpy()[p_],
                    "prediction": pred[p_],
                    "gate": gate,
                    "weight": w,
                }
            )
        )
    selected = pd.concat(sel, ignore_index=True)
    held = pos[(pos["shares"] != 0) & pos["price"].notna()].merge(
        book[["period", "equity_before"]], on="period"
    )
    held["weight"] = (held["shares"].abs() * held["price"]) / held["equity_before"]
    held = held.merge(s[["period", "symbol", "prediction"]], on=["period", "symbol"], how="left")
    held = held.merge(selected[["period", "symbol", "gate"]], on=["period", "symbol"], how="left")
    return s, selected, held[["period", "symbol", "prediction", "gate", "weight"]]


def order_impact(run: str, cfg: RunConfig, liq: pd.DataFrame) -> pd.DataFrame:
    """I of every order of the N = 1,000 Base account (period, symbol, rate)."""
    _, pos, _, _ = retrade_test(run, configure(cfg, "Base", USERS), liquidity=liq)
    o = pos[orders_sent(pos)].copy()
    o["rate"] = o["impact"] / ((o["shares"] - o["prev_shares"]).abs() * o["price"])
    return o[["period", "symbol", "rate"]]


def fresh_rate(frame: pd.DataFrame, liq: pd.DataFrame) -> np.ndarray:
    """I at N = 1,000 of a fresh entry of each row's position: weight x $20,000 per user."""
    f = frame.merge(liq.rename(columns={"session": "period"}), on=["period", "symbol"], how="left")
    return np.array(
        [
            impact_rate(w * ACCOUNT, s, a, USERS, 1.0, 1.0)
            for w, s, a in zip(f["weight"], f["sigma"], f["adv"], strict=True)
        ]
    )


def medians(frame: pd.DataFrame, col: str) -> tuple[float, float]:
    """(pooled median over name-days, median of the daily medians) of ``col``."""
    x = frame.dropna(subset=[col])
    if x.empty:
        return np.nan, np.nan
    return float(x[col].median()), float(x.groupby("period")[col].median().median())


def main() -> None:
    t0 = time.time()
    rows, repro = [], []
    for label in MODELS:
        run = METHODS[label]
        _, cfg = load_run(run)
        pool, panel, _ = panel_for(cfg)
        liq = load_liquidity(DATA, pool)
        scored, selected, held = name_days(run, cfg, panel)
        orders = order_impact(run, cfg, liq)
        for frame in (scored, selected, held):
            frame["abs_pred"] = frame["prediction"].abs()
        for frame in (selected, held):
            frame["ratio"] = frame["abs_pred"] / frame["gate"]
            frame["fresh_rate"] = fresh_rate(frame, liq)
        for window, (lo, hi) in WINDOWS.items():
            for name, f in (("all scored", scored), ("selected top-10", selected), ("held", held)):
                f = f[(f["period"] >= lo) & (f["period"] <= hi)]
                row = {"model": label, "window": window, "names": name}
                row["name_days"], row["days"] = len(f), f["period"].nunique()
                p, d = medians(f, "abs_pred")
                row["pred_bp_pooled"], row["pred_bp_daily_median"] = 1e4 * p, 1e4 * d
                if "ratio" in f:
                    row["ratio_pooled"], row["ratio_daily_median"] = medians(f, "ratio")
                    o = f.merge(orders, on=["period", "symbol"])
                    row["orders_n1000"] = len(o)
                    p, d = medians(o, "rate")
                    row["impact_n1000_order_bp_pooled"] = 1e4 * p
                    row["impact_n1000_order_bp_daily_median"] = 1e4 * d
                    p, d = medians(f, "fresh_rate")
                    row["impact_n1000_fresh_bp_pooled"] = 1e4 * p
                    row["impact_n1000_fresh_bp_daily_median"] = 1e4 * d
                rows.append(row)
            o = orders[(orders["period"] >= lo) & (orders["period"] <= hi)]
            p, d = medians(o, "rate")
            rows.append(
                {
                    "model": label,
                    "window": window,
                    "names": "every order of the N=1000 account",
                    "orders_n1000": len(o),
                    "days": o["period"].nunique(),
                    "impact_n1000_order_bp_pooled": 1e4 * p,
                    "impact_n1000_order_bp_daily_median": 1e4 * d,
                }
            )
        if label == LINEAR:
            repro.append(
                {
                    "statistic": "abs_pred_median",
                    "g5_value": G5_V29["abs_pred_median"],
                    "recomputed": float(scored["abs_pred"].median()),
                    "definition": "median |prediction| pooled over every scored name-day "
                    "(the whole universe, not only traded names), whole test path",
                }
            )
            repro.append(
                {
                    "statistic": "ratio_pred_to_gate_median",
                    "g5_value": G5_V29["ratio_pred_to_gate_median"],
                    "recomputed": float(selected["ratio"].median()),
                    "definition": "median |prediction| / cost-gate threshold pooled over the "
                    "selected top-10 name-days (before the gate), whole test path",
                }
            )
    tables = out_dir("tables")
    out = pd.DataFrame(rows)
    out.to_csv(tables / "P0-2_definitions.csv", index=False)
    rep = pd.DataFrame(repro)
    rep.to_csv(tables / "P0-2_g5_reproduction.csv", index=False)
    pd.set_option("display.width", 250)
    print(rep.to_string(index=False))
    print(out.round(2).to_string(index=False))
    print(f"runtime {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
