"""P0-0: re-trade every reported method's saved predictions and check them against its saved
backtest and against the numbers the final-experiments handoff quotes.

    python scripts/final/p0_0_reproduce.py

1. Test path: each method of ``common.METHODS`` re-traded from its saved test predictions; every
   metric must equal the run's saved ``backtest/metrics.json`` bit for bit.
2. The order-rule variants' validation scores: the 80-fold mean validation net Sharpe of the
   long-short (as reported) and long-only books of both frozen models, and the long-short one
   against each fold's recorded ``candidate_val_net_sharpe``.
Writes results/final/tables/P0-0_*.csv; prints the comparison with the quoted values and exits 1
if a saved number is not reproduced. A disagreement with a QUOTED value is reported, not fixed.
"""

from __future__ import annotations

import sys
import time

import pandas as pd
from common import (
    BOOKS,
    CAUSAL,
    FINAL,
    HYBRID,
    LINEAR,
    METHODS,
    MOMENTUM,
    QQQ_LABEL,
    SELECTED_GRID,
    VAL_MODELS,
    VOO_LABEL,
    differing_from_saved,
    folds_of,
    load_run,
    out_dir,
    recorded_val_sharpe,
    retrade_test,
    retrade_val,
    val_net_sharpe,
    with_trader,
)

#: (final $ minus VOO's, net Sharpe, max drawdown) as the handoff's section 1 quotes them.
QUOTED = {
    VOO_LABEL: (0, 0.85, -0.319),
    QQQ_LABEL: (17_082, 0.90, -0.366),
    MOMENTUM: (-13_801, 0.45, -0.626),
    SELECTED_GRID: (20_129, 0.71, -0.517),
    LINEAR: (93_478, 1.03, -0.358),
    HYBRID: (106_186, 1.07, -0.307),
    FINAL: (103_783, 1.06, -0.312),
    CAUSAL: (3_172, 0.61, -0.428),
}
QUOTED_VOO_END = 51_924
#: 80-fold mean validation net Sharpe, (long-short, long-only), as quoted.
QUOTED_VAL = {LINEAR: (0.873, 0.848), HYBRID: (0.838, 0.831)}


def main() -> None:
    t0 = time.time()
    tables = out_dir("tables")
    bad = []
    rows = []
    for label, run in METHODS.items():
        *_, m = retrade_test(run)
        diff = differing_from_saved(run, m)
        if diff:
            bad.append(f"{label}: {diff}")
        rows.append({"method": label, "run": run, **m, "metrics_differing_from_saved": len(diff)})
    t = pd.DataFrame(rows)
    voo_end = float(t.loc[t["method"] == VOO_LABEL, "end_equity"].iloc[0])
    t["usd_vs_voo"] = t["end_equity"] - voo_end
    for col, i, nd in (("usd_vs_voo", 0, 0), ("net_sharpe", 1, 2), ("max_drawdown", 2, 3)):
        q = t["method"].map(lambda s, i=i: QUOTED[s][i])
        t[f"quoted_{col}"] = q
        t[f"matches_quoted_{col}"] = t[col].round(nd) == q
    t.to_csv(tables / "P0-0_test_path.csv", index=False)
    print(f"VOO end equity {voo_end:,.2f} (quoted {QUOTED_VOO_END:,})")
    cols = ["method", "usd_vs_voo", "net_sharpe", "max_drawdown", "metrics_differing_from_saved"]
    print(t[cols + [c for c in t if c.startswith("matches_quoted")]].to_string(index=False))

    vrows = []
    for label, run in VAL_MODELS.items():
        _, cfg = load_run(run)
        long_only = with_trader(cfg, symbol_selection_strategy=BOOKS["long_only"])
        for fold in folds_of(run):
            ls = val_net_sharpe(retrade_val(run, fold)[3])
            lo = val_net_sharpe(retrade_val(run, fold, long_only)[3])
            rec = recorded_val_sharpe(run, fold)
            vrows.append(
                {"model": label, "fold": fold, "long_short": ls, "long_only": lo, "recorded": rec}
            )
            if ls != rec:
                bad.append(f"{label} {fold}: val {ls} != recorded {rec}")
    v = pd.DataFrame(vrows)
    v.to_csv(tables / "P0-0_val_folds.csv", index=False)
    s = v.groupby("model")[["long_short", "long_only", "recorded"]].mean()
    s["quoted_long_short"] = [QUOTED_VAL[m][0] for m in s.index]
    s["quoted_long_only"] = [QUOTED_VAL[m][1] for m in s.index]
    s.to_csv(tables / "P0-0_val_summary.csv")
    print(s.round(4).to_string())
    print(f"runtime {time.time() - t0:.0f}s")
    if bad:
        print("NOT REPRODUCED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every saved number reproduced exactly")


if __name__ == "__main__":
    main()
