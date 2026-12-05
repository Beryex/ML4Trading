"""What the final experiments share: where the frozen runs and the data live, the reported
methods, re-trading a run's saved predictions without writing into it, the bootstrap, and
choosing a new rule on validation before its test path is run once.

Every script in scripts/final/ re-trades SAVED predictions (no retraining): the test path from
each fold's predictions.parquet, a validation account from each fold's val/predictions.parquet.
``runs/report/`` (the Initial ML Solution's runs) is only ever read; outputs go to
``results/final/`` and ``runs/final/``, both git-ignored.
"""

from __future__ import annotations

import json
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from ml4trading.config import RunConfig
from ml4trading.metrics import sharpe
from ml4trading.pipeline import (
    benchmark_returns,
    load_daily_inputs,
    load_panel,
    score_book,
    window_periods,
)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RUNS = ROOT / "runs" / "report"
OUT = ROOT / "results" / "final"
TABLES = OUT / "tables"

#: The reported methods' names, as the reports use them.
VOO_LABEL = "Buy-and-hold VOO"
QQQ_LABEL = "Buy-and-hold QQQ"
MOMENTUM = "Weekly momentum"
SELECTED_GRID = "Selected (grid)"
LINEAR = "Linear (developed)"
HYBRID = "Hybrid (developed)"
FINAL = "Selected (developed)"  # the final model
CAUSAL = "Causal recipe choice (52)"
#: The reported methods -> their run directory under RUNS.
METHODS = {
    VOO_LABEL: "new/voo",
    QQQ_LABEL: "new/qqq",
    MOMENTUM: "new/weekly_mom",
    SELECTED_GRID: "sel_grid",
    LINEAR: "v29",
    HYBRID: "p3b",
    FINAL: "sel_final",
    CAUSAL: "causal_all",
}
#: The team's names (round 2) of the main table's methods that the labels above name otherwise
#: or not at all (``plotstyle.DISPLAY`` shows the picks' and the Vol switch's in the figures).
GRID_PICK = "Grid pick"  # SELECTED_GRID
PICK = "Linear-or-Hybrid pick"  # FINAL, the report's deployed model
REAL_TIME = "Real-time pick"  # CAUSAL
LINEAR_GRID = "Linear (grid)"
LIN3 = "3-feature ElasticNet"  # "Three-feature linear (per-fold grid)"; not lin3_ols (OLS)
LGBM_GRID = "LightGBM (grid)"
#: The Vol switch has no run of its own. Its test path is P1-2's walk-forward choice among its
#: switch configurations on Linear (developed) (``p1_2_controls.CAUSAL_PATH``, re-traded by
#: ``p1_2_vol_switch``), which deploys a different configuration in different months. Its
#: validation column quotes the 80-fold mean of ``SWITCH_CONFIG``, the configuration P1-2
#: reported as best on validation (the lead's ruling); the walk-forward choice's own per-fold
#: validation mean is R11-2's reference row (``r11_2_val_intervals.SWITCH_WALK``).
VOL_SWITCH = "Vol switch"
SWITCH_CONFIG = "q67 month"
#: The report's main table under the team's names -> run directory under RUNS (None: the Vol
#: switch), in the slides' order; the Real-time pick is in the report only.
MAIN_TABLE = {
    VOL_SWITCH: None,
    VOO_LABEL: METHODS[VOO_LABEL],
    QQQ_LABEL: METHODS[QQQ_LABEL],
    GRID_PICK: METHODS[SELECTED_GRID],
    PICK: METHODS[FINAL],
    LINEAR_GRID: "linear_grid",
    LIN3: "lin3",
    MOMENTUM: METHODS[MOMENTUM],
    LGBM_GRID: "nonlinear_grid",
    REAL_TIME: METHODS[CAUSAL],
}
#: The two frozen models that have saved validation predictions for every fold.
VAL_MODELS = {LINEAR: METHODS[LINEAR], HYBRID: METHODS[HYBRID]}
#: The two books the order-rule comparison trades: the trader's symbol_selection_strategy.
BOOKS = {"long_short": "BOTH", "long_only": "BUY_LONG"}
#: Every account's starting capital.
CAPITAL = 20_000.0
#: Buy-and-hold VOO's end equity on the test path, as the reports quote it.
EXPECTED_VOO_END = 51_923.77
#: The bootstrap's draws and seed, and its circular blocks: 12 folds, as a validation window is
#: 12 months and folds step by one month.
DRAWS = 10_000
SEED = 718
BLOCK = 12
#: Two predictions of the same row "differ" (an input or the model changed) above this. A row
#: whose inputs did not change is reproduced to 1e-16 or better -- the float64 rounding of the
#: linear model's matrix product, which moves with the number of rows multiplied at once --
#: while the smallest real input change seen between two nightly pulls moves one by about 3e-12.
TOL = 1e-12


def out_dir(*parts: str) -> Path:
    p = OUT.joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p


def run_dir_of(run: str | Path) -> Path:
    """A run directory (relative paths are under RUNS)."""
    return RUNS / run if not Path(run).is_absolute() else Path(run)


def load_run(run: str | Path) -> tuple[dict, RunConfig]:
    """(run.json, its RunConfig) of a run directory."""
    meta = json.loads((run_dir_of(run) / "run.json").read_text())
    return meta, RunConfig.from_dict(meta["config"])


def saved_backtest(run: str | Path, name: str) -> Path:
    """A file of the run's saved backtest (``ml4trading.backtest``'s outputs)."""
    return run_dir_of(run) / "backtest" / name


def saved_metrics(run: str | Path) -> dict:
    return json.loads(saved_backtest(run, "metrics.json").read_text())


def saved_daily(run: str | Path) -> pd.DataFrame:
    """The run's saved daily account (backtest/daily.csv), sessions as dates: per test session
    its equity before and after it and ``ret``, its after-cost return."""
    return pd.read_csv(saved_backtest(run, "daily.csv"), parse_dates=["session"])


def account_returns(label: str, daily: pd.DataFrame, m: dict) -> tuple[pd.Series, list[str]]:
    """(an account's daily after-cost returns, indexed by session; failures where they do not
    give its metrics ``m``: the net Sharpe exactly, its equity's daily changes, the end equity
    compounded from ``CAPITAL``). ``daily``: its daily frame (``saved_daily``, or a re-trade's);
    ``label`` names it in a failure."""
    r = daily.set_index("session")["ret"]
    eq, before = daily["equity"].to_numpy(), daily["equity_before"].to_numpy()
    bad = []
    if sharpe(r) != m["net_sharpe"]:
        bad.append(f"{label}: net Sharpe {sharpe(r)!r} != saved {m['net_sharpe']!r}")
    if len(r) != m["n_days"] or eq[-1] != m["end_equity"]:
        bad.append(f"{label}: sessions or end equity != saved")
    if before[0] != CAPITAL or not np.array_equal(before[1:], eq[:-1]):
        bad.append(f"{label}: the account is not one chained ${CAPITAL:,.0f} account")
    if np.abs(eq / before - 1.0 - r.to_numpy()).max() > 1e-12:  # agree to rounding
        bad.append(f"{label}: ret is not the equity's daily change")
    if abs(CAPITAL * np.prod(1.0 + r.to_numpy()) - m["end_equity"]) > 1e-6:
        bad.append(f"{label}: compounded returns miss the end equity")
    return r, bad


def voo_end_equity() -> tuple[float, list[str]]:
    """Buy-and-hold VOO's saved end equity on the test path (what "$ vs VOO" subtracts), and a
    failure unless it is the quoted ``EXPECTED_VOO_END``."""
    end = float(saved_metrics(METHODS[VOO_LABEL])["end_equity"])
    ok = round(end, 2) == EXPECTED_VOO_END
    return end, [] if ok else [f"VOO end equity {end:.2f} != {EXPECTED_VOO_END}"]


def differing_from_saved(run: str | Path, metrics: dict) -> list[str]:
    """The saved metrics a re-trade's ``metrics`` do not reproduce exactly, sorted."""
    saved = saved_metrics(run)
    return sorted(k for k in saved if metrics.get(k) != saved[k])


@cache
def _panel(method: str, model_json: str, k: int, data_dir: Path):
    cfg = RunConfig.from_dict(
        {
            "method": method,
            "K": k,
            "model": json.loads(model_json),
            "selector": {},
            "trader": {},
            "folds": {},
            "costs": {},
            "capital": 20000.0,
            "reinvest": True,
        }
    )
    pool, panel = load_panel(cfg, data_dir)
    return pool, panel, load_daily_inputs(cfg, data_dir, pool)


def panel_for(cfg: RunConfig, data_dir: Path = DATA):
    """(pool, labelled panel, daily inputs) for a config, cached per (method, model, K): every
    variant of a run's trader or costs re-trades on the same panel."""
    return _panel(cfg.method, json.dumps(cfg.model, sort_keys=True), cfg.K, Path(data_dir))


@cache
def benchmark(data_dir: Path = DATA) -> pd.Series:
    return benchmark_returns(Path(data_dir))


def folds_of(run: str | Path) -> list[str]:
    return list(load_run(run)[0]["folds"])


def fold_meta(run: str | Path, fold: str) -> dict:
    return json.loads((run_dir_of(run) / "folds" / fold / "fold.json").read_text())


def fold_predictions(run: str | Path, fold: str) -> pd.DataFrame:
    """One fold's saved test predictions (its test month)."""
    return pd.read_parquet(run_dir_of(run) / "folds" / fold / "predictions.parquet")


@cache
def _test_predictions(run_dir: Path) -> pd.DataFrame:
    return pd.concat([fold_predictions(run_dir, f) for f in folds_of(run_dir)], ignore_index=True)


def test_predictions(run: str | Path) -> pd.DataFrame:
    """The run's test predictions, every fold's month concatenated (the backtest's input)."""
    return _test_predictions(run_dir_of(run))


def test_path(run: str | Path) -> tuple[str, str]:
    folds = folds_of(run)
    first, last = fold_meta(run, folds[0]), fold_meta(run, folds[-1])
    return first["test"][0], last["test"][1]


def with_trader(cfg: RunConfig, **over) -> RunConfig:
    return replace(cfg, trader=replace(cfg.trader, **over))


def with_costs(cfg: RunConfig, **over) -> RunConfig:
    return replace(cfg, costs=replace(cfg.costs, **over))


def retrade_test(
    run: str | Path,
    cfg: RunConfig | None = None,
    data_dir: Path = DATA,
    predictions: pd.DataFrame | None = None,
    panel: pd.DataFrame | None = None,
    **kw,
):
    """(book, positions, daily, metrics) of the run's saved test predictions (or
    ``predictions``) traded over its test path under ``cfg`` (default: the run's own config),
    exactly as ``ml4trading.backtest`` does, without writing anything. ``panel``: one to trade
    on instead of the config's own (e.g. it plus another symbol's rows). ``kw`` goes to
    ``score_book``."""
    cfg = cfg or load_run(run)[1]
    _, own_panel, daily_inputs = panel_for(cfg, data_dir)
    panel = own_panel if panel is None else panel
    periods = window_periods(panel, test_path(run))
    preds = test_predictions(run) if predictions is None else predictions
    return score_book(preds, panel, periods, cfg, benchmark(Path(data_dir)), daily_inputs, **kw)


def val_predictions(run: str | Path, fold: str) -> pd.DataFrame:
    """One fold's saved validation predictions (period, symbol, prediction): the chosen
    candidate's, over its validation window after the embargo, universe selected on the train
    window."""
    preds = pd.read_parquet(run_dir_of(run) / "folds" / fold / "val" / "predictions.parquet")
    return preds[["period", "symbol", "prediction"]]


def retrade_val(
    run: str | Path,
    fold: str,
    cfg: RunConfig | None = None,
    data_dir: Path = DATA,
    predictions: pd.DataFrame | None = None,
    panel: pd.DataFrame | None = None,
    **kw,
):
    """(book, positions, daily, metrics) of one fold's validation account: the fold's saved
    validation predictions (``val_predictions``; or ``predictions``) traded from flat over the
    validation window minus its first ``embargo_days`` sessions, exactly as train.py scores
    candidates. ``panel`` and ``kw`` as in ``retrade_test``."""
    _, own = load_run(run)
    cfg = cfg or own
    panel = panel_for(cfg, data_dir)[1] if panel is None else panel
    fj = fold_meta(run, fold)
    preds = val_predictions(run, fold) if predictions is None else predictions
    periods = window_periods(panel, fj["val"], skip_sessions=own.folds.embargo_days)
    return score_book(preds, panel, periods, cfg, benchmark(Path(data_dir)), **kw)


def saved_choice(run: str | Path) -> list[dict]:
    """A selecting run's choice.json: per fold, what it chose on validation."""
    return json.loads((run_dir_of(run) / "choice.json").read_text())


def orders_sent(positions: pd.DataFrame) -> pd.Series:
    """Which rows of a positions frame are orders the account sent: shares changed, at a
    price."""
    return (positions["shares"] != positions["prev_shares"]) & positions["price"].notna()


def val_net_sharpe(metrics: dict) -> float:
    """A validation account's score as train.py takes it: its net Sharpe, 0 for an empty book
    (whose metrics have none)."""
    return metrics.get("net_sharpe", 0.0)


def recorded_val_sharpe(run: str | Path, fold: str) -> float:
    fj = fold_meta(run, fold)
    return float(fj["candidate_val_net_sharpe"][fj["chosen"]])


def recorded_val_scores(run: str | Path, folds: list[str] | None = None) -> pd.Series:
    """fold -> ``recorded_val_sharpe`` of ``folds`` (default: the run's own), in their order."""
    folds = folds_of(run) if folds is None else folds
    return pd.Series({f: recorded_val_sharpe(run, f) for f in folds}, name="val_net_sharpe")


def saved_table(name: str, **kw) -> pd.DataFrame:
    """An earlier task's table, tables/<name> (pandas' default float parsing reads these CSVs
    back exactly; a value that did not would fail a check, never pass one). ``kw`` goes to
    ``pd.read_csv``."""
    return pd.read_csv(TABLES / name, **kw)


def md_table(df: pd.DataFrame) -> str:
    """``df`` as a Markdown table, a missing value as an empty cell."""
    cells = df.astype(object).where(df.notna(), "")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * df.shape[1]]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in cells.itertuples(index=False)]
    return "\n".join(lines)


# ---------------------------------------------------------------- the bootstrap


def resample(n: int, block: int | None = None) -> np.ndarray:
    """(``DRAWS``, n) bootstrap indices into n elements, seed ``SEED``: an iid resample, or a
    circular block bootstrap of ``block`` consecutive elements."""
    rng = np.random.default_rng(SEED)
    if block is None:
        return rng.integers(0, n, size=(DRAWS, n))
    starts = rng.integers(0, n, size=(DRAWS, -(-n // block)))
    return ((starts[:, :, None] + np.arange(block)) % n).reshape(DRAWS, -1)[:, :n]


def boot_means(x, block: int | None = None) -> np.ndarray:
    """The mean of ``x`` on each of ``resample``'s draws."""
    x = np.asarray(x, dtype=float)
    return x[resample(len(x), block)].mean(axis=1)


def interval(draws) -> tuple[float, float]:
    """95% percentile interval of a statistic's bootstrap ``draws``."""
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi)


def boot_ci(x, block: int | None = None) -> tuple[float, float]:
    """95% percentile interval of the mean of ``x`` over ``resample``'s draws."""
    return interval(boot_means(x, block))


def p_two_sided(draws) -> float:
    """Two-sided bootstrap p of a statistic against zero from its bootstrap ``draws``: twice the
    smaller share of draws on either side of zero (a zero counts on both sides), at most 1."""
    d = np.asarray(draws)
    return min(1.0, 2.0 * min(int((d <= 0).sum()), int((d >= 0).sum())) / len(d))


def p_text(p: float) -> str:
    """A bootstrap p for a table: "< 2/DRAWS" (its smallest nonzero value) when no draw fell on
    the other side of zero."""
    return f"< {2 / DRAWS:g}" if p == 0 else f"{p:.4f}"


# ---------------------------------------------------------------- a new rule, chosen on validation
#
# A grid of candidates (the baseline, i.e. the reported rule, first) is scored on every validation
# account of both VAL_MODELS; per model, (a) the best 80-fold mean and (b) the causal choice are
# taken on validation only; then their test paths are run once, beside the baseline re-traded
# through the same code (an identity check) and as reported.

#: The test path that re-trades the baseline through an experiment's own code: an identity check
#: against the run's saved metrics.json, never reported.
RETRADED = "baseline (re-traded)"
#: A reported test path's metrics.
TEST_KEYS = (
    "net_sharpe",
    "end_equity",
    "max_drawdown",
    "total_spread_cost",
    "total_commission",
    "total_borrow",
    "n_trades",
    "annualized_return",
    "annualized_volatility",
    "beta",
    "alpha",
    "alpha_t",
)


def val_accounts(pool, val_chunk, folds: list[str], inputs: dict) -> pd.DataFrame:
    """Every validation account ``val_chunk`` scores, one row per (model, fold, candidate),
    sorted by model name and then chronologically. ``val_chunk((label, run, folds, inputs[run]))``
    returns the rows of ``folds`` of one of VAL_MODELS; ``pool`` runs each model's folds in two
    halves."""
    tasks = [
        (label, run, folds[j::2], inputs[run]) for label, run in VAL_MODELS.items() for j in (0, 1)
    ]
    v = pd.DataFrame([r for chunk in pool.map(val_chunk, tasks) for r in chunk])
    order = {f: i for i, f in enumerate(folds)}
    v = v.sort_values(["model", "fold"], key=lambda c: c.map(order) if c.name == "fold" else c)
    return v.reset_index(drop=True)


def baseline_val_failures(v: pd.DataFrame, baseline: str) -> list[str]:
    """The folds whose ``baseline`` validation account (``val_accounts``) does not score
    fold.json's recorded net Sharpe exactly."""
    bad = []
    for label, run in VAL_MODELS.items():
        base = v[(v["model"] == label) & (v["config"] == baseline)]
        for fold, got in zip(base["fold"], base["val_net_sharpe"], strict=True):
            if got != recorded_val_sharpe(run, fold):
                bad.append(f"{label} {fold}: baseline val {got} != recorded")
    return bad


def fold_scores(v: pd.DataFrame, label: str, folds: list[str], candidates) -> pd.DataFrame:
    """fold x candidate validation net Sharpe of one model, folds chronological, candidates in
    their order."""
    s = v[v["model"] == label].pivot(index="fold", columns="config", values="val_net_sharpe")
    return s.loc[folds, list(candidates)]


def versus_baseline(scores: pd.DataFrame, baseline: str) -> pd.DataFrame:
    """Per candidate (a column of ``scores``): its fold mean and median, its rank by the mean,
    and its paired fold difference to ``baseline``: mean, share above, 95% percentile intervals
    of the mean (``boot_ci``: iid, and circular blocks of ``BLOCK`` folds)."""
    base = scores[baseline].to_numpy()
    rows = []
    for name in scores.columns:
        x = scores[name].to_numpy()
        d = x - base
        r = {
            "config": name,
            "n_folds": len(x),
            "val_mean_net_sharpe": float(x.mean()),
            "val_median_net_sharpe": float(np.median(x)),
            "diff_vs_baseline": float(d.mean()),
            "share_folds_above_baseline": float((d > 0).mean()),
        }
        if name != baseline:
            r["diff_ci_lo"], r["diff_ci_hi"] = boot_ci(d)
            r["diff_block_ci_lo"], r["diff_block_ci_hi"] = boot_ci(d, BLOCK)
        rows.append(r)
    out = pd.DataFrame(rows)
    rank = out["val_mean_net_sharpe"].rank(ascending=False, method="min").astype(int)
    out.insert(3, "val_rank", rank)
    return out


def causal_choice(scores: pd.DataFrame) -> pd.DataFrame:
    """The Initial ML Solution's Part 6 rule: per fold B (``scores``' rows, chronological), the
    first candidate (``scores``' columns, in order) with the highest mean over the folds up to and
    including B."""
    running = scores.expanding().mean()
    rows = []
    for i, (fold, row) in enumerate(running.iterrows()):
        pick = row.index[int(np.argmax(row.to_numpy()))]
        rows.append(
            {
                "fold": fold,
                "chosen": pick,
                "running_mean_val_net_sharpe": float(row[pick]),
                "folds_in_mean": i + 1,
                "first_candidate_running_mean": float(row.iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def model_summaries(v: pd.DataFrame, folds: list[str], candidates, baseline: str) -> pd.DataFrame:
    """Each candidate against ``baseline`` (``versus_baseline``) on every model of VAL_MODELS,
    from its validation accounts in ``v``: one row per (model, candidate)."""
    summ = [
        versus_baseline(fold_scores(v, label, folds, candidates), baseline).assign(model=label)
        for label in VAL_MODELS
    ]
    return pd.concat(summ, ignore_index=True)


def choices(
    v: pd.DataFrame, folds: list[str], candidates, baseline: str, spec: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(summary, causal choice) of every model of VAL_MODELS, from its validation accounts in
    ``v``: ``model_summaries`` with its ``spec`` columns (``spec`` is indexed by candidate), and
    ``causal_choice``."""
    summ = model_summaries(v, folds, candidates, baseline).join(spec, on="config")
    keys = ["model", "config", *spec.columns]
    summ = summ[keys + [c for c in summ.columns if c not in keys]]
    causal = [
        causal_choice(fold_scores(v, label, folds, candidates)).assign(model=label)
        for label in VAL_MODELS
    ]
    return summ, pd.concat(causal, ignore_index=True)


def best_mean(summ: pd.DataFrame, baseline: str) -> str:
    """(a): the configuration other than ``baseline`` with the highest fold mean, ties to the
    earlier one."""
    g = summ[summ["config"] != baseline]
    return g["config"].iloc[int(np.argmax(g["val_mean_net_sharpe"].to_numpy()))]


def test_plans(
    summ: pd.DataFrame, causal: pd.DataFrame, folds: list[str], baseline: str, causal_path: str
) -> list[tuple[str, str, str, dict[str, str]]]:
    """Each model's test paths, (model, run, path, plan: fold -> candidate): the baseline
    re-traded (``RETRADED``), (a) ``best_mean`` throughout, (b) the causal choice month by month
    (path ``causal_path``). Prints each model's choices."""
    out = []
    for label, run in VAL_MODELS.items():
        best = best_mean(summ[summ["model"] == label], baseline)
        chosen = causal[causal["model"] == label].set_index("fold")["chosen"].to_dict()
        months = pd.Series(chosen).value_counts().to_dict()
        print(f"{label}: best validation mean {best}; causal choice (months) {months}")
        for path, plan in (
            (RETRADED, dict.fromkeys(folds, baseline)),
            ("best validation mean", dict.fromkeys(folds, best)),
            (causal_path, chosen),
        ):
            out.append((label, run, path, plan))
    return out


def retraded_failures(tests: list[dict]) -> list[str]:
    """The ``RETRADED`` test paths (dicts with model, run, path, metrics) that do not reproduce
    their run's saved metrics.json exactly."""
    bad = []
    for t in tests:
        if t["path"] == RETRADED and (diff := differing_from_saved(t["run"], t["metrics"])):
            bad.append(f"{t['model']} baseline test != saved metrics: {diff}")
    return bad


def test_metrics(m: dict, voo_end: float) -> dict:
    """A test path's reported metrics: ``TEST_KEYS`` of its metrics ``m``, its end equity minus
    VOO's ``voo_end`` and its total costs."""
    out = {k: m[k] for k in TEST_KEYS}
    out["usd_vs_voo"] = m["end_equity"] - voo_end
    out["total_costs"] = m["total_spread_cost"] + m["total_commission"] + m["total_borrow"]
    return out


def test_row(label: str, path: str, plan: dict, summ: pd.DataFrame, m: dict, voo_end: float):
    """One test path's reported numbers: ``plan`` (fold -> candidate), its candidate's
    validation mean when it holds one throughout, and ``test_metrics``."""
    configs = pd.Series(plan).value_counts()
    row = {"model": label, "path": path}
    if len(configs) == 1:
        name = configs.index[0]
        mean = summ.loc[(summ["model"] == label) & (summ["config"] == name), "val_mean_net_sharpe"]
        row |= {"config": name, "val_mean_net_sharpe": mean.item()}
    else:
        row["config"] = "; ".join(f"{n} ({c} mo)" for n, c in configs.items())
    return row | test_metrics(m, voo_end)


def test_table(
    tests: list[dict],
    summ: pd.DataFrame,
    folds: list[str],
    baseline: str,
    voo_end: float,
    extra: dict | None = None,
) -> pd.DataFrame:
    """The reported test paths (``test_row``): each model's baseline as reported (its saved
    metrics.json), then every path of ``tests`` (dicts with model, path, plan, metrics) but the
    ``RETRADED`` ones. ``extra``: more columns, {name: the reported baseline's value}; a test
    path's come from its dict."""
    extra = extra or {}
    plan = dict.fromkeys(folds, baseline)
    rows = [
        test_row(label, "baseline (as reported)", plan, summ, saved_metrics(run), voo_end) | extra
        for label, run in VAL_MODELS.items()
    ]
    for t in tests:
        if t["path"] != RETRADED:
            row = test_row(t["model"], t["path"], t["plan"], summ, t["metrics"], voo_end)
            rows.append(row | {k: t[k] for k in extra})
    return pd.DataFrame(rows)


def new_rule_trials(grid, baseline: str) -> pd.DataFrame:
    """The trial count's entries: each configuration of ``grid``, a new rule scored on
    validation once per model of VAL_MODELS, and ``baseline``, the reported rule."""
    models = "; ".join(VAL_MODELS)
    rows = [
        {
            "item": name,
            "models": models,
            "new_trials": len(VAL_MODELS),
            "note": "a new rule scored on validation",
        }
        for name in grid
    ]
    rows.append(
        {
            "item": baseline,
            "models": models,
            "new_trials": 0,
            "note": "the reported rule, already counted",
        }
    )
    return pd.DataFrame(rows)
