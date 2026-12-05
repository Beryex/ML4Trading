"""One look for every final-experiments figure: 16:9 PNGs readable at slide size, each entity
always in the same color, and the data behind each figure saved as a CSV beside it.

Colors: the six categorical slots below, in this fixed order, pass the adjacent-pair
colour-vision checks on a white surface (worst adjacent CVD delta E 11.8, normal-vision 20.5).
Four sit below 3:1 contrast on white, so every figure labels its lines directly at their ends
and ships its CSV as the table view. Benchmarks are gray reference lines, not categorical slots.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import (  # noqa: E402
    CAUSAL,
    FINAL,
    GRID_PICK,
    HYBRID,
    LINEAR,
    MOMENTUM,
    PICK,
    QQQ_LABEL,
    REAL_TIME,
    SELECTED_GRID,
    VOL_SWITCH,
    VOO_LABEL,
)
from matplotlib.dates import DateFormatter, YearLocator  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

#: Fixed entity -> color, shared by every figure (color follows the entity, never its rank).
COLOR = {
    FINAL: SLOTS[0],
    CAUSAL: SLOTS[1],
    MOMENTUM: SLOTS[2],
    SELECTED_GRID: SLOTS[3],
    LINEAR: SLOTS[4],
    HYBRID: SLOTS[5],
    VOO_LABEL: "#4d4d4d",
    QQQ_LABEL: "#9c9c9c",
}
#: P1-2's volatility switch (the Vol switch) and its static-mix control. The switch shares F1
#: with the Linear-or-Hybrid pick, weekly momentum and the Grid pick (SLOTS[0], [2], [3]) and F9
#: with Linear and the mix (SLOTS[4], [3]), so it takes the palette's red stepped darker
#: (#ec4647 -> #d63536, clear of Linear's magenta): every pair of F1's colors and of F9's passes
#: the colour-vision checks (worst CVD delta E 11.8, normal-vision 18.5). The free orange slot
#: (the Real-time pick's) would not: beside the yellow its normal-vision delta E is 12.4. The mix
#: reuses SLOTS[3], the Grid pick's, which F9 does not show.
SWITCH, STATIC_MIX = "Volatility switch", "Static VOO/model mix"
COLOR |= {SWITCH: "#d63536", STATIC_MIX: SLOTS[3]}
#: The team's names, shown by every figure (and its CSV) for the slides and the report; tables
#: and identity checks keep the internal labels. No slide shows the Real-time pick.
DISPLAY = {FINAL: PICK, SELECTED_GRID: GRID_PICK, CAUSAL: REAL_TIME, SWITCH: VOL_SWITCH}
#: Pilot accounts: participants take the categorical slots in id order (the private figure);
#: the two groups' means the first two (the slides' figure); benchmarks stay gray.
PILOT_COLOR = {f"P{i}": SLOTS[i - 1] for i in range(1, 7)} | {
    "recommendation": SLOTS[0],
    "control": SLOTS[1],
    "Follow-all": "#191919",
    "VOO": "#9c9c9c",
}
#: Rule variants of one method share its color and differ by line style.
RULE_STYLE = {"Base": "-", "A": "--", "B": ":"}

FIGSIZE = (13.33, 7.5)  # 16:9 at 100 dpi -> 1333 x 750; saved at 150 dpi
DPI = 150
#: An account-value chart's dollar ticks (each a doubling of the one below), and its end labels'
#: minimum vertical spacing in decades.
ACCOUNT_TICKS = [10_000, 20_000, 40_000, 80_000, 160_000]
ACCOUNT_LABEL_GAP = 0.05


def shown(label: str) -> str:
    """``label`` under the team's name, if it has one (``DISPLAY``)."""
    return DISPLAY.get(label, label)


def usd(x: float) -> str:
    return f"\\${x:,.0f}"  # escaped: two bare $ in one label would start mathtext


def minus(text: str) -> str:
    """``text`` with its hyphens set as minus signs."""
    return text.replace("-", "−")


def figure(title: str, subtitle: str | None = None):
    plt.rcParams.update(
        {
            "font.size": 15,
            "axes.titlesize": 20,
            "axes.labelsize": 15,
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 13,
            "axes.edgecolor": TEXT_2,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT_2,
            "ytick.color": TEXT_2,
            "text.color": TEXT,
            "lines.linewidth": 2.0,
        }
    )
    fig, ax = plt.subplots(figsize=FIGSIZE)
    ax.set_title(title, loc="left", fontweight="bold", pad=28 if subtitle else 12)
    if subtitle:
        ax.text(0, 1.015, subtitle, transform=ax.transAxes, color=TEXT_2, fontsize=14, va="bottom")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    return fig, ax


def label_line_ends(ax, series: dict[str, tuple[float, float, str]], min_gap: float) -> None:
    """Direct labels at line ends: {label: (x, y, color)}, nudged apart vertically by at least
    ``min_gap`` (in data units of the y-axis) so they never overlap. Text stays in text ink;
    a short colored dash beside it carries the identity."""
    items = sorted(series.items(), key=lambda kv: kv[1][1])
    ys: list[float] = []
    for _, (_, y, _) in items:
        ys.append(max(y, ys[-1] + min_gap) if ys else y)
    for (label, (x, _, color)), y in zip(items, ys, strict=True):
        ax.annotate(
            f"— {label}",
            xy=(x, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=12,
            color=TEXT,
        )
        ax.annotate(  # the colored dash drawn over the text's own
            "—",
            xy=(x, y),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=12,
            color=color,
            fontweight="bold",
        )


def account_chart(
    ax,
    equity: pd.DataFrame,
    colors: dict[str, str],
    ylim: tuple[float, float],
    styles: dict[str, str] | None = None,
):
    """Accounts' values over a path of sessions: each column of ``equity`` (one account's value
    per session) a line in ``colors`` and ``styles`` (solid unless listed), drawn in column order
    (the last on top) as log10 on a linear axis, so that ``label_line_ends`` spaces the end
    labels in decades, each labelled with its final balance; dollar ticks ``ACCOUNT_TICKS``
    inside ``ylim`` (dollars), a tick a year."""
    ends = {}
    for name in equity.columns:
        value = equity[name].dropna()
        s = np.log10(value)
        ax.plot(
            s.index,
            s,
            color=colors[name],
            ls=(styles or {}).get(name, "-"),
            solid_joinstyle="round",
            solid_capstyle="round",
        )
        ends[f"{name} {usd(value.iloc[-1])}"] = (s.index[-1], s.iloc[-1], colors[name])
    # the ticks before the limits: setting ticks widens the limits to hold them
    ax.set_yticks(np.log10(ACCOUNT_TICKS), [usd(t / 1000) + "K" for t in ACCOUNT_TICKS])
    ax.set_ylim(np.log10(ylim[0]), np.log10(ylim[1]))
    ax.set_xlim(equity.index[0] - pd.Timedelta(days=20), equity.index[-1] + pd.Timedelta(days=4))
    ax.xaxis.set_major_locator(YearLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%Y"))
    ax.set_ylabel("Account value (log scale)")
    label_line_ends(ax, ends, ACCOUNT_LABEL_GAP)


def save(fig, path_png: Path, data: pd.DataFrame) -> None:
    """The PNG and the CSV it was drawn from, in the tables/ folder beside figures/:
    figures/X.png -> tables/X.csv, figures/<set>/X.png -> tables/<set>_X.csv."""
    path_png = Path(path_png)
    path_png.parent.mkdir(parents=True, exist_ok=True)
    folder, prefix = path_png.parent, ""
    if folder.name != "figures":
        folder, prefix = folder.parent, f"{folder.name}_"
    tables = folder.parent / "tables"
    tables.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path_png, dpi=DPI, facecolor="white")
    plt.close(fig)
    data.to_csv(tables / f"{prefix}{path_png.stem}.csv", index=False)
