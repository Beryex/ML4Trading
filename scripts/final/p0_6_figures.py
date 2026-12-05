"""P0-6: the two slide figures of the test path, each with the CSV it is drawn from.

    python scripts/final/p0_6_figures.py

F1 (figures/F1_account_value.png): each method's $20,000 account, after costs, valued every
session of the test path (the daily frame's ``equity``), on a log scale, labelled at its end
with its final balance.
F2 (figures/F2_sharpe_by_year.png): net Sharpe by calendar year of the buy-and-hold VOO, the
final model and the causal recipe choice, as ``ml4trading.metrics.summarize_by_year`` defines
it (the year's daily net returns); 2026 covers January to August only.

Every account is re-traded from the run's saved test predictions (``common.retrade_test``);
exits 1 if an account value or a by-year Sharpe differs from the run's saved backtest/daily.csv
or by_year.csv. Writes results/final/figures/F*.png and results/final/tables/F*.csv.
"""

from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
from common import (
    CAUSAL,
    FINAL,
    METHODS,
    MOMENTUM,
    QQQ_LABEL,
    SELECTED_GRID,
    VOO_LABEL,
    benchmark,
    load_run,
    out_dir,
    retrade_test,
    saved_backtest,
    saved_daily,
)
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path
from plotstyle import COLOR, TEXT, TEXT_2, account_chart, figure, minus, save, usd

from ml4trading.metrics import summarize_by_year

#: F1's lines in drawing order: the gray benchmarks underneath, the final model on top.
F1_METHODS = [VOO_LABEL, QQQ_LABEL, MOMENTUM, SELECTED_GRID, CAUSAL, FINAL]
F2_METHODS = [VOO_LABEL, FINAL, CAUSAL]  # top to bottom within each year
#: Final balances as the task quotes them (whole dollars), checked, not enforced.
QUOTED_END = {
    VOO_LABEL: 51_924,
    QQQ_LABEL: 69_006,
    MOMENTUM: 38_123,
    SELECTED_GRID: 72_053,
    FINAL: 155_707,
    CAUSAL: 55_096,
}
BAR_PX, GAP_PX, END_PX = 18, 2, 4  # bar thickness, gap between a year's bars, data-end radius
START = 20_000  # every account's capital
REFERENCE = "#a6a6a6"  # the starting-balance line


def condition(daily: pd.DataFrame) -> str:
    s = daily["session"]
    return (
        f"{usd(START)} account, after costs, test {s.min():%Y-%m-%d} to {s.max():%Y-%m-%d}"
        f" ({len(s):,} sessions)"
    )


def account_value(
    daily: dict[str, pd.DataFrame],
    path,
    methods=F1_METHODS,
    names: dict | None = None,
    ylim: tuple[float, float] = (9_000, 180_000),
) -> None:
    """F1 of ``methods`` (in drawing order), each shown under its name in ``names`` if any,
    between ``ylim`` dollars."""
    name = {m: (names or {}).get(m, m) for m in methods}
    equity = pd.concat({name[m]: daily[m].set_index("session")["equity"] for m in methods}, axis=1)
    fig, ax = figure("Account value over the test period", condition(daily[VOO_LABEL]))
    ax.axhline(np.log10(START), color=REFERENCE, linewidth=1.2, zorder=1)
    account_chart(ax, equity, {name[m]: COLOR[m] for m in methods}, ylim)
    ax.text(
        equity.index[-1],
        np.log10(START),
        f"{usd(START)} start ",
        color=TEXT_2,
        fontsize=12,
        ha="right",
        va="bottom",
    )
    out = equity.reset_index().rename(columns={"index": "session"})
    out["session"] = out["session"].dt.strftime("%Y-%m-%d")
    save(fig, path, out)


def hbar(ax, y: float, v: float, h: float, color: str) -> None:
    """A horizontal bar from 0 to ``v`` centred on ``y``, ``h`` thick (data units), drawn as one
    path: its data end rounded by END_PX pixels, square at the zero baseline."""
    (x0, y0), (x1, y1) = ax.transData.transform([(0, 0), (1, 1)])
    rx = np.sign(v) * min(END_PX / abs(x1 - x0), abs(v) / 2)
    ry = min(END_PX / abs(y1 - y0), h / 2)
    lo, hi = y - h / 2, y + h / 2
    verts = [(0, lo), (v - rx, lo), (v, lo), (v, lo + ry), (v, hi - ry), (v, hi), (v - rx, hi)]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO] + [Path.CURVE3] * 2
    verts, codes = verts + [(0, hi), (0, lo)], codes + [Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), color=color, linewidth=0))


def sharpe_by_year(
    by_year: dict[str, pd.DataFrame],
    daily: pd.DataFrame,
    path,
    methods=F2_METHODS,
    names: dict | None = None,
) -> None:
    """F2 of ``methods`` (top to bottom within each year), each shown under its name in
    ``names`` if any; the final model's values in bold."""
    name = {m: (names or {}).get(m, m) for m in methods}
    years = by_year[VOO_LABEL][["year", "full_year"]].reset_index(drop=True)
    last = daily["session"].max()
    years["year_label"] = [
        str(y) if full else f"{y} ({pd.Timestamp(y, 1, 1):%b}–{last:%b})"
        for y, full in zip(years["year"], years["full_year"], strict=True)
    ]
    sharpe = pd.DataFrame({m: by_year[m]["net_sharpe"].to_numpy() for m in methods})
    fig, ax = figure(
        "Net Sharpe ratio by calendar year",
        condition(daily) + f"; {years['year_label'].iloc[-1]} is a part year",
    )
    ax.set_ylim(len(years) - 0.45, -0.55)  # 2020 at the top
    ax.set_xlim(np.floor(sharpe.min().min() * 4 - 1) / 4, np.ceil(sharpe.max().max() * 4 + 1) / 4)
    ax.set_yticks(range(len(years)), years["year_label"])
    ax.tick_params(axis="y", length=0)
    ax.yaxis.grid(False)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Net Sharpe ratio (daily net returns, annualized)")
    ax.legend(
        handles=[Patch(color=COLOR[m], label=name[m]) for m in methods],
        loc="lower left",
        frameon=True,
        framealpha=1,
        edgecolor="none",
    )
    fig.tight_layout()  # fix the axes' size before sizing the bars in pixels
    px = abs(ax.transData.transform((0, 1))[1] - ax.transData.transform((0, 0))[1])
    h, pitch = BAR_PX / px, (BAR_PX + GAP_PX) / px
    ax.axvline(0, color=TEXT_2, linewidth=1, zorder=3)
    for i in range(len(years)):
        for j, m in enumerate(methods):
            y, v = i + (j - (len(methods) - 1) / 2) * pitch, sharpe.loc[i, m]
            hbar(ax, y, v, h, COLOR[m])
            ax.annotate(
                minus(f"{v:.2f}"),
                xy=(v, y),
                xytext=(5 if v >= 0 else -5, 0),
                textcoords="offset points",
                ha="left" if v >= 0 else "right",
                va="center",
                fontsize=11,
                color=TEXT if m == FINAL else TEXT_2,
                fontweight="bold" if m == FINAL else "normal",
            )
    save(fig, path, pd.concat([years, sharpe.rename(columns=name)], axis=1))


def retraded(methods, by_year_methods) -> tuple[dict, dict, list[str]]:
    """(daily frame, by-year frame, failures) of each of ``methods`` re-traded from its run's
    saved test predictions (by year only for ``by_year_methods``): a failure where an account
    value or a by-year Sharpe differs from the run's saved backtest/daily.csv or by_year.csv.
    Prints each end balance beside the quoted one."""
    daily, by_year, bad = {}, {}, []
    for m in methods:
        run = METHODS[m]
        book, positions, d, _ = retrade_test(run)
        saved = saved_daily(run)
        if not d[["session", "equity"]].equals(saved[["session", "equity"]]):
            bad.append(f"{m}: account value differs from the saved daily.csv")
        daily[m] = d
        if m in by_year_methods:
            y = summarize_by_year(book, load_run(run)[1].K, positions, benchmark(), d)
            saved = pd.read_csv(saved_backtest(run, "by_year.csv"))
            if not y[["year", "net_sharpe", "full_year"]].equals(
                saved[["year", "net_sharpe", "full_year"]]
            ):
                bad.append(f"{m}: by-year Sharpe differs from the saved by_year.csv")
            by_year[m] = y
        end = d["equity"].iloc[-1]
        print(
            f"{m:27s} {d['session'].iloc[-1]:%Y-%m-%d} end {end:12,.2f} "
            f"(quoted {QUOTED_END[m]:,}: {'ok' if round(end) == QUOTED_END[m] else 'DIFFERS'})"
        )
    return daily, by_year, bad


def main() -> None:
    t0 = time.time()
    figures = out_dir("figures")
    daily, by_year, bad = retraded(F1_METHODS, F2_METHODS)
    account_value(daily, figures / "F1_account_value.png")
    sharpe_by_year(by_year, daily[VOO_LABEL], figures / "F2_sharpe_by_year.png")
    print(
        pd.DataFrame({m: by_year[m].set_index("year")["net_sharpe"] for m in F2_METHODS}).round(2)
    )
    print(f"runtime {time.time() - t0:.0f}s")
    if bad:
        print("NOT REPRODUCED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every plotted number equals the runs' saved backtest")


if __name__ == "__main__":
    main()
