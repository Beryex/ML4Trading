"""Three slide figures of the P0-5, P1-1 and P1-2 results, each drawn from its task's saved tables
(no re-trading) and saved with the CSV it is drawn from (``plotstyle.save``).

    cd scripts/final && ../../.venv/bin/python p1_figures.py   # a few seconds

F7 (figures/F7_long_short_validation.png): P0-5's paired fold differences, long-short minus
long-only, of net Sharpe, annualized volatility and max drawdown depth, for Linear and Hybrid
(developed): the 80-fold mean with its 95% bootstrap intervals (folds iid, the decision rule's;
and 12-fold circular blocks), one panel per metric (tables/P0-5_val_paired.csv).
F8 (figures/F8_fewer_stocks_validation.png): P1-1's 80-fold mean validation net Sharpe of the
12 restrictions and the baseline, per model (tables/P1-1_val_summary.csv).
F9 (figures/F9_vol_switch.png): the test path's account value (log scale) of Linear (developed)
always in the model, the Vol switch (the volatility switch's causal choice), its matched static
mix (the q80 month mix: the causal path's main pick), that mix's cost-free blend (dashed, in the
mix's color: ``p1_2_controls.test_blend``) and buy-and-hold VOO, the switch's in-model months shaded
(tables/P1-2c_test_daily.csv, P1-2c_test.csv, P1-2c_test_blend.csv; the months from
P1-2_states.csv and P1-2_causal_choice.csv).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from common import HYBRID, LINEAR, METHODS, TABLES, VAL_MODELS, VOO_LABEL, folds_of, out_dir
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from p1_2_controls import (
    ALWAYS_VOO,
    AT_ZERO,
    CAUSAL_MIX,
    CAUSAL_PATH,
    blend_name,
    causal_plan,
    mix_name,
    saved_states,
    test_blend,
    voo_shares,
)
from p1_2_vol_switch import test_windows
from plotstyle import (
    COLOR,
    DISPLAY,
    GRID,
    STATIC_MIX,
    SWITCH,
    TEXT,
    TEXT_2,
    account_chart,
    figure,
    minus,
    save,
)

MODELS = list(VAL_MODELS)  # Linear, Hybrid: top to bottom
SHORT = {LINEAR: "Linear", HYBRID: "Hybrid"}
MARKER = dict(marker="o", markersize=10, markeredgecolor="white", markeredgewidth=2)


# ---------------------------------------------------------------- F7

#: metric -> (panel label, scale, sign): the plotted difference is sign x scale x P0-5's.
#: Max drawdown is signed in P0-5 (a positive difference = shallower); F7 plots its depth.
F7_METRICS = {
    "net_sharpe": ("Net Sharpe ratio", 1.0, 1.0),
    "annualized_volatility": ("Volatility, ann. (points)", 100.0, 1.0),
    "max_drawdown": ("Max drawdown depth (points)", 100.0, -1.0),
}


def f7_data() -> pd.DataFrame:
    d = pd.read_csv(TABLES / "P0-5_val_paired.csv")
    rows = []
    for r in d[d["metric"].isin(F7_METRICS)].itertuples():
        _, scale, sign = F7_METRICS[r.metric]
        lo, hi = sorted((sign * scale * r.ci_lo, sign * scale * r.ci_hi))
        blo, bhi = sorted((sign * scale * r.block_ci_lo, sign * scale * r.block_ci_hi))
        rows.append(
            {
                "model": r.model,
                "metric": r.metric,
                "plotted": F7_METRICS[r.metric][0],
                "diff_long_short_minus_long_only": sign * scale * r.mean_diff,
                "ci_lo_iid": lo,
                "ci_hi_iid": hi,
                "ci_lo_block12": blo,
                "ci_hi_block12": bhi,
                "n_folds": r.n_folds,
            }
        )
    return pd.DataFrame(rows)


def f7(path) -> None:
    data = f7_data()
    title = "Keep shorting: lower volatility and drawdown,\nSharpe not significantly different"
    fig, ax = figure(
        title,
        "Validation, 80 folds per model: long-short minus long-only, paired by fold.\n"
        "Dot: the mean; thick: its 95% interval, folds iid (the rule's); thin: 12-fold blocks",
    )
    ax.set_title(title, loc="left", fontweight="bold", pad=50)  # room for two subtitle lines
    ax.set_axis_off()
    panels = ax.get_subplotspec().subgridspec(1, 3, wspace=0.3)
    for i, (metric, (label, _, _)) in enumerate(F7_METRICS.items()):
        p = fig.add_subplot(panels[0, i])
        d = data[data["metric"] == metric].set_index("model").loc[MODELS]
        for y, (model, r) in enumerate(d.iterrows()):
            color = COLOR[model]
            p.plot(
                [r.ci_lo_block12, r.ci_hi_block12],
                [y, y],
                color=color,
                lw=1.2,
                solid_capstyle="round",
            )
            p.plot([r.ci_lo_iid, r.ci_hi_iid], [y, y], color=color, lw=5, solid_capstyle="round")
            v = r.diff_long_short_minus_long_only
            p.plot([v], [y], color=color, zorder=4, **MARKER)
            text = f"{v:+.3f}" if metric == "net_sharpe" else f"{v:+.1f}"
            p.annotate(
                minus(text),
                (v, y),
                xytext=(0, 13),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=13,
                color=TEXT,
                bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"},
            )
        p.axvline(0, color=TEXT_2, lw=1.2, zorder=1)
        lo = min(data.loc[data["metric"] == metric, "ci_lo_block12"].min(), 0)
        hi = max(data.loc[data["metric"] == metric, "ci_hi_block12"].max(), 0)
        pad = 0.12 * (hi - lo)
        p.set_xlim(lo - pad, hi + pad)
        p.set_ylim(len(MODELS) - 0.4, -0.7)
        p.set_yticks(range(len(MODELS)), [SHORT[m] for m in MODELS] if i == 0 else [])
        p.tick_params(axis="y", length=0, labelsize=15)
        p.set_xlabel(label + ("" if metric == "net_sharpe" else "\n← lower with shorting"))
        p.grid(True, axis="x", color=GRID, lw=0.8)
        p.grid(False, axis="y")
        p.set_axisbelow(True)
        for side in ("top", "right", "left"):
            p.spines[side].set_visible(False)
    save(fig, path, data)


# ---------------------------------------------------------------- F8


def f8_label(r) -> str:
    if r.criterion == "none":
        return "All names, k = 10 (baseline)"
    name = {"mom_12_1": "12-1 momentum", "dollar_volume": "Dollar volume"}[r.criterion]
    return f"{name}, M = {int(r.M)}, k = {int(r.k)}"


def f8(path) -> None:
    s = pd.read_csv(TABLES / "P1-1_val_summary.csv")
    s["label"] = [f8_label(r) for r in s.itertuples()]
    wide = s.pivot(index="label", columns="model", values="val_mean_net_sharpe")[MODELS]
    base = f8_label(s[s["criterion"] == "none"].iloc[0])
    rest = wide.drop(index=base)
    order = [base, *rest.mean(axis=1).sort_values(ascending=False).index]
    wide = wide.loc[order]
    n_best = int((rest.max(axis=1) > wide.loc[base].min()).sum())
    title = "None of the 12 fewer-stock rules beats the baseline"
    fig, ax = figure(
        title,
        "Validation, 80-fold mean net Sharpe. Each window keeps its M names\n"
        "best by a trailing criterion and holds k of them a day",
    )
    ax.set_title(title, loc="left", fontweight="bold", pad=50)  # room for two subtitle lines
    y = np.array([0.0, *np.arange(1, len(order)) + 0.5])  # a gap below the baseline
    ax.axhspan(-0.5, 0.5, color="#f0f0f0", zorder=0, lw=0)
    for j, model in enumerate(MODELS):
        color = COLOR[model]
        ax.axvline(wide.loc[base, model], color=color, lw=1.2, alpha=0.7, zorder=1)
        ax.plot(wide[model], y + (j - 0.5) * 0.3, ls="none", color=color, zorder=3, **MARKER)
    ax.set_yticks(y, order)
    ax.get_yticklabels()[0].set_fontweight("bold")
    ax.get_yticklabels()[0].set_color(TEXT)
    ax.set_ylim(y[-1] + 0.7, -0.7)
    ax.tick_params(axis="y", length=0, labelsize=13)
    ax.yaxis.grid(False)
    ax.spines["left"].set_visible(False)
    lo, hi = wide.min().min(), wide.max().max()
    ax.set_xlim(np.floor(lo * 10 - 0.5) / 10, np.ceil(hi * 10 + 0.5) / 10)
    ax.set_xlabel("80-fold mean validation net Sharpe ratio")
    handles = [Line2D([], [], ls="none", color=COLOR[m], label=m, **MARKER) for m in MODELS]
    handles.append(Line2D([], [], color=TEXT_2, lw=1.2, label="each model's baseline"))
    ax.legend(handles=handles, loc="lower right", frameon=True, framealpha=1, edgecolor="none")
    out = wide.reset_index().rename(columns={"label": "configuration"})
    out["is_baseline"] = out["configuration"] == base
    out["n_restrictions_above_a_baseline"] = n_best
    save(fig, path, out)


# ---------------------------------------------------------------- F9


def in_model_sessions(label: str) -> pd.Series:
    """Each test session -> whether the causal switch of ``label`` follows the model."""
    st, plan = saved_states().set_index("session"), causal_plan(label)
    windows = test_windows(folds_of(METHODS[label]))
    parts = [st.loc[lo:hi, plan[f]] for f, (lo, hi) in windows.items()]
    return pd.concat(parts).rename("switch_in_model")


def spans(on: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """(first, last) session of each run of True."""
    runs, start, prev = [], None, None
    for day, flag in on.items():
        if flag and start is None:
            start = day
        if not flag and start is not None:
            runs.append((start, prev))
            start = None
        prev = day
    if start is not None:
        runs.append((start, prev))
    return runs


def f9(path) -> None:
    label = LINEAR
    share = voo_shares()[CAUSAL_MIX]
    mix = mix_name(share, CAUSAL_MIX)
    names = {  # in drawing order, the switch on top
        ALWAYS_VOO: VOO_LABEL,
        AT_ZERO: "Always the model",
        mix: f"Static mix, {100 * share:.0f}% VOO",
        CAUSAL_PATH: DISPLAY[SWITCH],
    }
    blend = "Cost-free blend (bound)"  # the mix's, drawn under it
    colors = {
        VOO_LABEL: COLOR[VOO_LABEL],
        names[AT_ZERO]: COLOR[label],
        blend: COLOR[STATIC_MIX],
        names[mix]: COLOR[STATIC_MIX],
        names[CAUSAL_PATH]: COLOR[SWITCH],
    }
    daily = pd.read_csv(TABLES / "P1-2c_test_daily.csv", parse_dates=["session"])
    mine = daily[(daily["model"] == label) & daily["path"].isin(names)]
    equity = mine.pivot(index="session", columns="path", values="equity")[list(names)]
    equity = equity.rename(columns=names)
    equity.insert(2, blend, test_blend(daily, label, share)[1])
    test = pd.read_csv(TABLES / "P1-2c_test.csv").set_index(["model", "path"])
    blends = pd.read_csv(TABLES / "P1-2c_test_blend.csv").set_index(["model", "blend"])
    stats = {
        names[AT_ZERO]: test.loc[(label, "always the model (as reported)")],
        blend: blends.loc[(label, blend_name(share, CAUSAL_MIX))],
        names[mix]: test.loc[(label, mix)],
        names[CAUSAL_PATH]: test.loc[(label, CAUSAL_PATH)],
        VOO_LABEL: test.loc[(VOO_LABEL, VOO_LABEL)],
    }

    def sharpe_dd(n: str) -> str:
        r = stats[n]
        return minus(f"{r['net_sharpe']:.2f} / {100 * r['max_drawdown']:.0f}%")

    on = in_model_sessions(label).reindex(equity.index)
    sw, mx = names[CAUSAL_PATH], names[mix]
    title = (
        f"Net Sharpe / max DD: {sw} {sharpe_dd(sw)}, always the model"
        f" {sharpe_dd(names[AT_ZERO])},\nstatic mix {sharpe_dd(mx)}, cost-free blend"
        f" {sharpe_dd(blend)}, VOO {sharpe_dd(VOO_LABEL)}"
    )
    fig, ax = figure(
        title,
        f"Linear (developed) on the test path, \\$20,000 account after costs. Shaded: the"
        f" {sw} follows the model ({100 * on.mean():.0f}% of days)",
    )
    # at 20 pt the first line reaches the figure's edge
    ax.set_title(title, loc="left", fontweight="bold", pad=28, fontsize=19)
    for a, b in spans(on):
        ax.axvspan(a, b + pd.Timedelta(days=1), color=COLOR[SWITCH], alpha=0.10, lw=0, zorder=0)
    ylim = (12_000, max(200_000, equity.max().max() * 1.1))
    account_chart(ax, equity, colors, ylim, styles={blend: "--"})
    ax.legend(
        handles=[Patch(color=COLOR[SWITCH], alpha=0.25, label=f"{sw} in the model")],
        loc="upper left",
        frameon=True,
        framealpha=1,
        edgecolor="none",
    )
    out = equity.join(on).reset_index()
    out["session"] = out["session"].dt.strftime("%Y-%m-%d")
    save(fig, path, out)


def main() -> None:
    figures = out_dir("figures")
    f7(figures / "F7_long_short_validation.png")
    f8(figures / "F8_fewer_stocks_validation.png")
    f9(figures / "F9_vol_switch.png")
    print("F7, F8, F9 written to", figures)


if __name__ == "__main__":
    main()
