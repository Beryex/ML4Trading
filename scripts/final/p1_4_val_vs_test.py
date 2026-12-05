"""P1-4: does validation rank configurations the way test does?

    python scripts/final/p1_4_val_vs_test.py        # about 3 minutes with 4 worker processes

The configurations are the 52 candidates of the causal recipe choice (``causal_all``'s
``splice.candidates``): the two per-fold grids (``runs/report/linear_grid``, ``nonlinear_grid``)
and 50 development runs (``runs/dev/<name>`` of the runs tree ``runs/report`` belongs to). All
were scored on validation before; nothing here is chosen on the test numbers, so no trial is
added.

1. Validation: a configuration's fold score is the one the causal choice used, fold.json's
   ``candidate_val_net_sharpe[chosen]`` (``common.recorded_val_sharpe``; for a grid, that fold's
   chosen grid point). Its 80-fold mean is the x of the comparison. Check: the causal rule
   re-applied to these scores (``common.causal_choice``: per fold B the first candidate, in
   ``splice.candidates`` order, with the highest mean over folds F2020-01..B) reproduces
   ``causal_all/choice.json`` exactly, and each of ``causal_all``'s fold links points at the
   chosen candidate's fold.
2. Test: each configuration's saved test predictions re-traded over the test path under its own
   run config (``common.retrade_test``; the order rule, costs and capital are the same for all
   52, ``make_causal_selection.py`` checked that). A run older than some model parameter gets
   the method's default for it (``own_config``), as ``make_report_runs.py`` fills the grids';
   only ``hold_overnight`` and the symbol pool reach the backtest. Net Sharpe and the final
   $20,000 account minus VOO's (``saved_metrics`` of buy-and-hold VOO, $51,923.77). Every
   configuration with a saved backtest must reproduce its metrics.json exactly, and so must the
   report runs that are copies of a candidate (``REPORT_COPIES``).
3. Spearman rank correlation of the mean validation net Sharpe with (a) the test net Sharpe and
   (b) $ vs VOO, with a 95% percentile bootstrap interval over configurations (drawn with
   replacement, ``common.resample``); the same within each family with at least ``MIN_FAMILY``
   members. Families from each run's method and model config: Grid (a per-fold grid), Hybrid
   (LightGBM boosted from a linear fit, ``init_model`` linear), Linear, Nonlinear. The 80
   validation windows cover 2019-01 .. 2026-07, so all but the first overlap the test path's
   months: beside the 80-fold mean, the same correlations of the mean over the folds whose
   validation window ends before the test path starts (F2020-01, i.e. 2019), whose months the
   test never sees.
4. Per fold: the Spearman of that single fold's validation net Sharpe with (a) and (b), beside
   the months of its validation window inside the test path (0 for F2020-01, 1 .. 11 for
   F2020-02 .. F2020-12, 12 from F2021-01 on); per group of folds by those months, the spread of
   the per-fold correlations and their Spearman with the months.
5. A split of the test path at ``SPLIT`` (2023-01-01, about its middle): the mean validation net
   Sharpe over the folds whose validation window ends before it (F2020-01 .. F2023-01) and over
   those whose window starts on or after it (F2024-01 .. F2026-08), each against the test net
   Sharpe of either half (the Sharpe of the test path's daily net returns before / from the
   split). The same half of validation and test scores the same market years; the other half
   never sees them. Check: the whole path's daily net returns give its saved net Sharpe.
6. Figure F6: test vs validation net Sharpe, one dot per configuration, colored by family,
   VOO's test Sharpe as a reference line; the configurations the causal choice deployed and the
   two developed models labelled.

Writes results/final/tables/P1-4_configurations.csv (one row per configuration),
P1-4_spearman.csv, P1-4_val_folds.csv (the 80 x 52 fold scores), P1-4_rho_by_fold.csv,
P1-4_rho_by_overlap.csv, figures/F6_val_vs_test.png and tables/F6_val_vs_test.csv. Exits 1 if a
check fails.
"""

from __future__ import annotations

import multiprocessing as mp
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from common import (
    CAUSAL,
    HYBRID,
    LINEAR,
    METHODS,
    RUNS,
    SELECTED_GRID,
    VOO_LABEL,
    causal_choice,
    differing_from_saved,
    fold_meta,
    folds_of,
    load_run,
    out_dir,
    recorded_val_sharpe,
    resample,
    retrade_test,
    run_dir_of,
    saved_backtest,
    saved_choice,
    saved_metrics,
    test_path,
    voo_end_equity,
)
from scipy.stats import rankdata

from ml4trading import config
from ml4trading.config import RunConfig
from ml4trading.metrics import sharpe

WORKERS = 4
MIN_FAMILY = 10  # members a family needs for its own correlation
#: The grids' candidate names -> their report runs; every other candidate is ``DEV / name``.
GRIDS = {"linear grid": "linear_grid", "nonlinear grid": "nonlinear_grid"}
DEV = RUNS.resolve().parent / "dev"
#: Candidates whose test predictions a reported run re-links: both saved backtests must hold.
DEVELOPED = {"v29-v24-a00003": LINEAR, "p3b-hybrid-30": HYBRID}
REPORT_COPIES = {name: METHODS[label] for name, label in DEVELOPED.items()}
FAMILIES = ["Nonlinear", "Linear", "Grid", "Hybrid"]  # drawing order: the largest underneath
DOT_S, RING_S = 110, 330  # marker areas, points^2: a 10.5 pt dot, an 18 pt ring around it
LABEL_ROOM = 0.36  # x-axis room right of the rightmost dot, for labels: a share of the data span
LABEL_STEP = 2  # points: the label column's downward search step
LABEL_HALF_HEIGHT = 12  # display px: half a label's box, the column's first try under the last
#: Label offsets (points) tried first where the dots crowd: the two hybrids sit just left of the
#: best linear ones, so their labels go up-left rather than across those dots to the column.
LABEL_AT = {"p3b-hybrid-30": (-30, 22), "p3a-hybrid-100": (-44, 10)}
#: The test measures each validation score is correlated with.
TARGETS = ("test_net_sharpe", "usd_vs_voo")
#: Where the split check (module docstring, 5) cuts the test path, and the validation folds.
SPLIT = "2023-01-01"
#: (validation score, test measure) pairs of P1-4_spearman.csv: the 80-fold mean, the one fold
#: before the test path, then the split check -- each half of validation against the same half
#: of the test path and against the other half.
PAIRS = [
    *(("val_mean_net_sharpe", target) for target in TARGETS),
    *(("val_pre_test_net_sharpe", target) for target in TARGETS),
    ("val_before_split_net_sharpe", "test_net_sharpe_before_split"),
    ("val_before_split_net_sharpe", "test_net_sharpe_after_split"),
    ("val_after_split_net_sharpe", "test_net_sharpe_after_split"),
    ("val_after_split_net_sharpe", "test_net_sharpe_before_split"),
]
#: Groups of folds by the months of their validation window inside the test path (label: the
#: inclusive range).
OVERLAP_GROUPS = {
    "0": (0, 0),
    "1-6": (1, 6),
    "7-11": (7, 11),
    "0-11": (0, 11),
    "12": (12, 12),
    "all": (0, 12),
}
TEST_COLUMNS = [
    "net_sharpe",
    "end_equity",
    "max_drawdown",
    "annualized_return",
    "annualized_volatility",
    "beta",
    "n_trades",
]


def candidate_dir(name: str) -> Path:
    return run_dir_of(GRIDS[name]) if name in GRIDS else DEV / name


def own_config(name: str) -> RunConfig:
    """The run's config, a model parameter the run predates set to the method's default."""
    _, cfg = load_run(candidate_dir(name))
    return replace(cfg, model={**config.resolve(cfg.method).model, **cfg.model})


def family(name: str) -> str:
    meta, cfg = load_run(candidate_dir(name))
    if meta.get("grid"):
        return "Grid"
    if cfg.method == "linear":
        return "Linear"
    return "Hybrid" if cfg.model.get("init_model", "none") == "linear" else "Nonlinear"


# ---------------------------------------------------------------- validation


def val_scores(names: list[str], folds: list[str]) -> pd.DataFrame:
    """fold x configuration: the validation net Sharpe the causal choice ranked on."""
    out = {}
    for name in names:
        d = candidate_dir(name)
        if folds_of(d) != folds:
            raise ValueError(f"{name}: different folds")
        out[name] = [recorded_val_sharpe(d, f) for f in folds]
    return pd.DataFrame(out, index=folds)


def recorded_choice() -> list[dict]:
    """causal_all's choice.json: per fold, the candidate deployed and its running mean."""
    return saved_choice(METHODS[CAUSAL])


def causal_choice_failures(scores: pd.DataFrame, recorded: list[dict]) -> list[str]:
    """The causal rule re-applied to ``scores`` against causal_all's ``recorded`` choice and
    its fold links."""
    causal = run_dir_of(METHODS[CAUSAL])
    ours = causal_choice(scores).set_index("fold")
    bad = []
    for rec in recorded:
        got = ours.loc[rec["fold"]]
        mine = (got["chosen"], got["running_mean_val_net_sharpe"])
        if mine != (rec["chosen"], rec["running_mean_val_sharpe"]):
            bad.append(f"causal choice {rec['fold']}: {mine[0]} != recorded {rec['chosen']}")
        link = (causal / "folds" / rec["fold"]).resolve()
        if link != (candidate_dir(rec["chosen"]) / "folds" / rec["fold"]).resolve():
            bad.append(f"causal_all/folds/{rec['fold']} does not link {rec['chosen']}'s fold")
    return bad


# ---------------------------------------------------------------- test


def _test_task(name: str) -> tuple[dict, pd.Series]:
    """One configuration's test-path metrics and daily net returns (by session): its saved
    predictions under its own config."""
    _, _, daily, metrics = retrade_test(candidate_dir(name), own_config(name))
    return metrics, daily.set_index("session")["ret"]


def reproduction_failures(tests: dict[str, dict]) -> tuple[dict[str, str], list[str]]:
    """({configuration: its saved backtests checked, under runs/}, those not reproduced)."""
    checked, bad = {}, []
    for name, m in tests.items():
        runs = [candidate_dir(name)] + ([REPORT_COPIES[name]] if name in REPORT_COPIES else [])
        found = [run for run in runs if saved_backtest(run, "metrics.json").exists()]
        where = [str(run_dir_of(r).resolve().relative_to(RUNS.resolve().parent)) for r in found]
        checked[name] = ";".join(where)
        for run, w in zip(found, where, strict=True):
            diff = differing_from_saved(run, m)
            if diff:
                bad.append(f"{name} ({w}): test metrics differ from the saved ones: {diff}")
    return checked, bad


# ---------------------------------------------------------------- correlation


def spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Row-wise Spearman correlation (average ranks for ties) of two (draws, n) arrays."""
    rx, ry = rankdata(x, axis=-1), rankdata(y, axis=-1)
    rx, ry = rx - rx.mean(-1, keepdims=True), ry - ry.mean(-1, keepdims=True)
    with np.errstate(invalid="ignore"):  # a draw of one repeated configuration has no ranking
        return (rx * ry).sum(-1) / np.sqrt((rx**2).sum(-1) * (ry**2).sum(-1))


def correlations(t: pd.DataFrame) -> pd.DataFrame:
    """Spearman of each (validation score, test measure) of ``PAIRS``, overall and within each
    family large enough, with its bootstrap interval (empty for a smaller family)."""
    rows = []
    for group, g in ({"All": t} | {f: t[t["family"] == f] for f in FAMILIES}).items():
        idx = resample(len(g))
        for val, target in PAIRS:
            row = {"group": group, "n": len(g), "validation": val, "test": target}
            if len(g) >= MIN_FAMILY:
                x, y = g[val].to_numpy(), g[target].to_numpy()
                boot = spearman(x[idx], y[idx])
                lo, hi = np.nanquantile(boot, [0.025, 0.975])
                row |= {"spearman": float(spearman(x, y)), "ci95_lo": lo, "ci95_hi": hi}
                row["draws_without_ranking"] = int(np.isnan(boot).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def overlap_months(window: list[str], path: tuple[str, str]) -> int:
    """The calendar months of a validation ``window`` (first, last day) inside the test
    ``path``."""
    months = pd.period_range(window[0], window[1], freq="M")
    return int(months.isin(pd.period_range(path[0], path[1], freq="M")).sum())


def rho_by_fold(scores: pd.DataFrame, t: pd.DataFrame, windows: dict, path) -> pd.DataFrame:
    """Per fold: its validation window, the months of it inside the test ``path``, and the
    Spearman over the configurations of that one fold's validation net Sharpe with each test
    measure of ``TARGETS``."""
    test = t.set_index("config").loc[scores.columns]
    rows = []
    for fold, s in scores.iterrows():
        row = {"fold": fold, "val_start": windows[fold][0], "val_end": windows[fold][1]}
        row["overlap_months"] = overlap_months(windows[fold], path)
        for target in TARGETS:
            row[f"rho_{target}"] = float(spearman(s.to_numpy(), test[target].to_numpy()))
        rows.append(row)
    return pd.DataFrame(rows)


def rho_by_overlap(by_fold: pd.DataFrame) -> pd.DataFrame:
    """Per group of ``OVERLAP_GROUPS`` and test measure: the spread of the per-fold correlations
    and, where the months vary inside the group, their Spearman with the months."""
    rows = []
    for group, (lo, hi) in OVERLAP_GROUPS.items():
        g = by_fold[by_fold["overlap_months"].between(lo, hi)]
        for target in TARGETS:
            rho = g[f"rho_{target}"]
            row = {"overlap_months": group, "folds": len(g), "test": target}
            row |= {"median": rho.median(), "q25": rho.quantile(0.25), "q75": rho.quantile(0.75)}
            row |= {"min": rho.min(), "max": rho.max(), "share_below_0_2": (rho < 0.2).mean()}
            months = g["overlap_months"].to_numpy()
            if np.ptp(months) > 0:
                row["spearman_vs_overlap"] = float(spearman(rho.to_numpy(), months))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- figure


def label_of(name: str, months: int) -> str:
    head = DEVELOPED.get(name, name)
    return f"{head}, {months} mo" if months else head


def place_labels(ax, labels: list[tuple], avoid: list, column_x: float):
    """Direct labels (text, x, y, offset tried first or None): each beside its dot where its
    text overlaps no marker, legend, reference line or earlier label and stays inside the axes;
    the rest in a column starting at display x ``column_x``, top to bottom in the order of their
    dots' heights (so no two leader lines cross), each as near its dot's height as is free.
    ``avoid``: display boxes already taken."""
    from matplotlib.text import Text
    from plotstyle import TEXT, TEXT_2

    renderer = ax.figure.canvas.get_renderer()
    inside = ax.get_window_extent(renderer)
    pt = 72 / ax.figure.dpi  # points per display pixel
    taken = list(avoid)

    def put(text: str, x: float, y: float, dx: float, dy: float):
        """The label's text box if it fits at offset (dx, dy) points (and is kept), else None."""
        ann = ax.annotate(
            text,
            xy=(x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="left" if dx > 0 else "right",
            va="center",
            fontsize=12,
            color=TEXT,
            arrowprops={
                "arrowstyle": "-",
                "color": TEXT_2,
                "lw": 0.8,
                "shrinkA": 2,
                "shrinkB": np.sqrt(RING_S) / 2,
            },
            zorder=5,
        )
        ann.update_positions(renderer)  # then the text's own box, without its leader line
        box = Text.get_window_extent(ann, renderer).expanded(1.04, 1.2)
        fits = inside.containsx(box.x0) and inside.containsx(box.x1)
        fits &= inside.containsy(box.y0) and inside.containsy(box.y1)
        if fits and not any(box.overlaps(b) for b in taken):
            taken.append(box)
            return box
        ann.remove()
        return None

    near = [
        (r * np.cos(a), r * np.sin(a))
        for r in (12, 24)
        for a in np.deg2rad([0, 25, -25, 180, 155, -155])
    ]
    rest = [
        (text, x, y)
        for text, x, y, first in labels
        if not any(put(text, x, y, dx, dy) for dx, dy in ([first] if first else []) + near)
    ]
    below = inside.y1  # display y the next column label's box must stay under
    for text, x, y in sorted(rest, key=lambda lab: -lab[2]):
        px, py = ax.transData.transform((x, y))
        for k in range(200):  # down from the dot's height or from under the last column label
            dy = (min(py, below - LABEL_HALF_HEIGHT) - py) * pt - k * LABEL_STEP
            box = put(text, x, y, (column_x - px) * pt, dy)
            if box is not None:
                below = box.y0
                break
        else:
            raise RuntimeError(f"no free place for the label {text!r}")


def figure_f6(t: pd.DataFrame, rho: float, voo_sharpe: float, path: Path) -> None:
    # imported here, not at the top: the spawned workers import this module and never draw
    from matplotlib.lines import Line2D
    from matplotlib.transforms import Bbox
    from plotstyle import COLOR, SLOTS, TEXT, TEXT_2, figure, save

    family_color = {
        "Linear": COLOR[LINEAR],
        "Hybrid": COLOR[HYBRID],
        "Grid": COLOR[SELECTED_GRID],  # the grid splice's color
        "Nonlinear": SLOTS[0],
    }
    fig, ax = figure(
        f"Mean validation vs test net Sharpe, {len(t)} configurations: Spearman ρ = {rho:.2f}",
        "One dot per candidate of the causal recipe choice. Test: its saved predictions "
        "re-traded, after costs, 2020-01-02 to 2026-08-28",
    )
    x, y = t["val_mean_net_sharpe"], t["test_net_sharpe"]
    pad_x, pad_y = 0.05 * (x.max() - x.min()), 0.08 * (y.max() - y.min())
    ax.set_xlim(x.min() - pad_x, x.max() + LABEL_ROOM * (x.max() - x.min()))
    ax.set_ylim(min(y.min(), voo_sharpe) - pad_y, max(y.max(), voo_sharpe) + pad_y)
    ax.axhline(voo_sharpe, color="#9c9c9c", linewidth=1.5, zorder=1)
    ax.text(
        ax.get_xlim()[0],
        voo_sharpe,
        f" Buy-and-hold VOO {voo_sharpe:.2f}",
        color=TEXT_2,
        fontsize=12,
        ha="left",
        va="bottom",
    )
    deployed = t["months_deployed"] > 0
    for f in FAMILIES:
        g = t[t["family"] == f]
        ax.scatter(
            g["val_mean_net_sharpe"],
            g["test_net_sharpe"],
            s=DOT_S,
            color=family_color[f],
            edgecolors="white",
            linewidths=1.5,
            zorder=3,
            label=f"{f} ({len(g)})",
        )
    ax.scatter(
        x[deployed],
        y[deployed],
        s=RING_S,
        facecolors="none",
        edgecolors=TEXT,
        linewidths=1.5,
        zorder=4,
    )
    ax.set_xlabel("Validation net Sharpe, mean of the 80 folds")
    ax.set_ylabel("Test net Sharpe (whole test path)")
    handles, names = ax.get_legend_handles_labels()
    ring = Line2D([], [], ls="", marker="o", ms=np.sqrt(RING_S), mfc="none", mec=TEXT, mew=1.5)
    legend = ax.legend(
        handles + [ring],
        names + ["Deployed by the causal choice (months in label)"],
        loc="lower right",
        frameon=True,
        framealpha=1,
        edgecolor="none",
        borderaxespad=0.6,
    )
    fig.tight_layout()  # fix the axes before placing labels in display space
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    avoid = [legend.get_window_extent(renderer)]
    for xy, ringed in zip(ax.transData.transform(np.column_stack([x, y])), deployed, strict=True):
        px = np.sqrt(RING_S if ringed else DOT_S) / 72 * fig.dpi / 2 + 2  # radius, display px
        avoid.append(Bbox.from_extents(*(xy - px), *(xy + px)))
    for child in ax.texts:  # the VOO line's label
        avoid.append(child.get_window_extent(renderer))
    inside, voo_y = ax.get_window_extent(renderer), ax.transData.transform((0, voo_sharpe))[1]
    avoid.append(Bbox.from_extents(inside.x0, voo_y - 3, inside.x1, voo_y + 3))
    shown = t[deployed | t["config"].isin(DEVELOPED)].sort_values("months_deployed")
    labels = [
        (
            label_of(r.config, r.months_deployed),
            r.val_mean_net_sharpe,
            r.test_net_sharpe,
            LABEL_AT.get(r.config),
        )
        for r in shown.itertuples()
    ]
    ring_px = np.sqrt(RING_S) / 72 * fig.dpi / 2
    column_x = ax.transData.transform((x.max(), 0))[0] + ring_px + 16
    place_labels(ax, labels[::-1], avoid, column_x)  # the most deployed first: nearest its dot
    cols = ["config", "family", "val_mean_net_sharpe", "test_net_sharpe", "months_deployed"]
    data = t[cols].assign(labelled=t["config"].isin(shown["config"]), voo_test_sharpe=voo_sharpe)
    save(fig, path, data)


# ---------------------------------------------------------------- main


def main() -> None:
    t0 = time.time()
    tables, figures = out_dir("tables"), out_dir("figures")
    meta, _ = load_run(METHODS[CAUSAL])
    names, folds = list(meta["splice"]["candidates"]), list(meta["folds"])
    scores = val_scores(names, folds)
    recorded = recorded_choice()
    bad = causal_choice_failures(scores, recorded)
    print(f"{len(names)} configurations x {len(folds)} folds; causal choice reproduced: {not bad}")
    scores.rename_axis("fold").reset_index().melt(
        id_vars="fold", var_name="config", value_name="val_net_sharpe"
    ).to_csv(tables / "P1-4_val_folds.csv", index=False)

    ctx = mp.get_context("spawn")
    # one task per child: each configuration loads its own panel, so none is kept cached
    with ProcessPoolExecutor(WORKERS, mp_context=ctx, max_tasks_per_child=1) as ex:
        done = dict(zip(names, ex.map(_test_task, names), strict=True))
    print(f"test re-trades done in {time.time() - t0:.0f}s", flush=True)
    tests, daily = {n: m for n, (m, _) in done.items()}, {n: r for n, (_, r) in done.items()}
    checked, not_reproduced = reproduction_failures(tests)
    bad += not_reproduced
    bad += [
        f"{n}: daily net Sharpe != saved"
        for n in names
        if sharpe(daily[n]) != tests[n]["net_sharpe"]
    ]

    voo_end, failures = voo_end_equity()
    voo_sharpe = float(saved_metrics(METHODS[VOO_LABEL])["net_sharpe"])
    bad += failures
    deployed = pd.Series([r["chosen"] for r in recorded]).value_counts()
    causal = METHODS[CAUSAL]  # its folds' windows are every candidate's
    windows, path = {f: fold_meta(causal, f)["val"] for f in folds}, test_path(causal)
    pre = [f for f in folds if windows[f][1] < path[0]]
    before = [f for f in folds if windows[f][1] < SPLIT]
    after = [f for f in folds if windows[f][0] >= SPLIT]
    split = pd.Timestamp(SPLIT)
    t = pd.DataFrame(
        {
            "config": names,
            "family": [family(n) for n in names],
            "months_deployed": [int(deployed.get(n, 0)) for n in names],
            "val_mean_net_sharpe": scores.mean().to_numpy(),
            "val_folds": len(folds),
            "val_pre_test_net_sharpe": scores.loc[pre].mean().to_numpy(),
            "val_pre_test_folds": ";".join(pre),
            "val_before_split_net_sharpe": scores.loc[before].mean().to_numpy(),
            "val_after_split_net_sharpe": scores.loc[after].mean().to_numpy(),
            "test_net_sharpe_before_split": [
                sharpe(daily[n][daily[n].index < split]) for n in names
            ],
            "test_net_sharpe_after_split": [
                sharpe(daily[n][daily[n].index >= split]) for n in names
            ],
        }
    )
    t = t.join(pd.DataFrame([tests[n] for n in names])[TEST_COLUMNS].add_prefix("test_"))
    t["usd_vs_voo"] = t["test_end_equity"] - voo_end
    t["beats_voo_usd"] = t["usd_vs_voo"] > 0
    t["beats_voo_sharpe"] = t["test_net_sharpe"] > voo_sharpe
    t["val_rank"] = t["val_mean_net_sharpe"].rank(ascending=False, method="min").astype(int)
    t["test_sharpe_rank"] = t["test_net_sharpe"].rank(ascending=False, method="min").astype(int)
    t["usd_rank"] = t["usd_vs_voo"].rank(ascending=False, method="min").astype(int)
    t["saved_backtests_reproduced"] = t["config"].map(checked)
    t = t.sort_values("val_rank", kind="stable").reset_index(drop=True)
    t.to_csv(tables / "P1-4_configurations.csv", index=False)

    c = correlations(t)
    c.to_csv(tables / "P1-4_spearman.csv", index=False)
    main_row = (c["group"] == "All") & (c["validation"] == "val_mean_net_sharpe")
    rho = float(c.loc[main_row & (c["test"] == "test_net_sharpe"), "spearman"].iloc[0])
    figure_f6(t, rho, voo_sharpe, figures / "F6_val_vs_test.png")
    by_fold = rho_by_fold(scores, t, windows, path)
    by_fold.to_csv(tables / "P1-4_rho_by_fold.csv", index=False)
    by_overlap = rho_by_overlap(by_fold)
    by_overlap.to_csv(tables / "P1-4_rho_by_overlap.csv", index=False)

    show = ["config", "family", "months_deployed", "val_mean_net_sharpe", "val_rank"]
    show += ["test_net_sharpe", "test_sharpe_rank", "usd_vs_voo"]
    print(t[show].round(3).to_string(index=False))
    print(c.round(3).to_string(index=False))
    print(by_fold.round(3).to_string(index=False))
    print(by_overlap.round(3).to_string(index=False))
    halves = [f"{h[0]}..{h[-1]} ({len(h)} folds)" for h in (before, after)]
    print(f"split at {SPLIT}: validation {halves[0]} before it, {halves[1]} from it")
    print(f"VOO: end {voo_end:,.2f}, test net Sharpe {voo_sharpe:.4f}")
    print(
        f"beat VOO on test: {int(t['beats_voo_usd'].sum())} of {len(t)} on $, "
        f"{int(t['beats_voo_sharpe'].sum())} on net Sharpe"
    )
    for col, what in (("test_net_sharpe", "net Sharpe"), ("usd_vs_voo", "$ vs VOO")):
        best = t.loc[t[col].idxmax()]
        rank = f"validation rank {best['val_rank']} of {len(t)}"
        print(f"best test {what}: {best['config']} ({rank})")
    print("saved backtests checked:", ", ".join(f"{n} ({w})" for n, w in checked.items() if w))
    print(f"runtime {time.time() - t0:.0f}s")
    if bad:
        print("NOT REPRODUCED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every check passed")


if __name__ == "__main__":
    main()
