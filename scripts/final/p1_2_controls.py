"""P1-2 controls: is the volatility switch's gain timing, or just holding VOO most of the time?

    cd scripts/final && ../../.venv/bin/python p1_2_controls.py --part mix      # ~3 min, 4 workers
    cd scripts/final && ../../.venv/bin/python p1_2_controls.py --part placebo  # ~9 min, 4 workers

No retraining: every book re-trades saved predictions (``common.retrade_val`` /
``retrade_test``) on P1-2's panel (the model's plus VOO's K = 390 rows,
``p1_2_vol_switch.extended_panel``). The switches are P1-2's, re-traded through its own code
(``p1_2_vol_switch.retrade_switch_val`` / ``retrade_switch_test``): the two configurations run on
test, q67 and q80 decided monthly, and on test also the causal choice's month-by-month path
(``tables/P1-2_causal_choice.csv``).

(a) The matched static mix (``--part mix``; new validation-scored configurations, so trials).
    For each switch configuration c, s(c) = the share of days it holds VOO on validation, 1 -
    the 80-fold mean of its validation accounts' share of days in the model
    (``tables/P1-2_val_summary.csv``; the same for both models, fixed before test). The mix holds
    s of the account in VOO and 1 - s in the model's book, every session: ``score_book``'s
    ``sleeve`` (``ml4trading.book.Sleeve``, off by default) splits each session's budget, sizes
    s x budget of VOO under buy-and-hold VOO's own trader (one name, max_symbol_weight 1.0,
    sizing friction 2: it trades only when the drift is worth the cost) and trades the model's
    predictions as an account of (1 - s) x budget under the run's trader (its cost gate and
    whole-share sizing see that smaller account). So the mix is rebalanced DAILY at the book's
    normal costs; it never switches. Scored on validation like every candidate
    (``common.val_net_sharpe``).
    The second control, the cost-free blend: per account, the daily return s x VOO alone's +
    (1 - s) x always the model's (the mix's accounts at s = 1 and s = 0), i.e. the two accounts
    blended every day at no extra cost -- the mix without its smaller model account's whole-share
    rounding, cost gate and per-order minimum commissions, a bound on what holding s in VOO is
    worth. Not a book and nothing is chosen on it, so no trial; VOO alone neither (a benchmark).
    Validation: each candidate's and control's 80-fold mean and its paired fold difference to
    always the model, and per switch the paired difference switch - its mix and switch - its
    blend, with ``common.boot_ci`` (iid and 12-fold blocks). Test, once: each mix beside its
    switch, the causal choice (beside the q80 mix, its main pick) and always the model: net
    Sharpe, $ vs VOO, max drawdown; and each blend's test path.
(b) The timing placebo (``--part placebo``; test only, a diagnostic: nothing is chosen on it, no
    trials). A monthly switch's test path is a sequence of 80 months, each in the model or in
    VOO. A placebo keeps the number of in-model months and moves them: every circular shift of
    the sequence by 1..79 months (keeps the runs, i.e. how long it stays in), and ``--draws``
    random permutations of the months (seed ``common.SEED``; the same permutations for every
    sequence). Each placebo path is re-traded exactly as the switch is (VOO's sessions under
    VOO's trader, every switch paying its costs). The causal path's few months decided every 5
    sessions are in the model on part of their days; in its sequence a month counts as in the
    model when most of its sessions are (that rounded sequence, re-traded unshifted, is reported
    beside the actual path). Reported: where the actual switch's test net Sharpe and $ vs VOO
    fall in each placebo distribution (percentile: share of placebos below it, ties half), and
    the placebo median, 5th and 95th percentiles.

Identity checks (exit 1 when one fails): P1-2's states recomputed == tables/P1-2_states.csv; the
mix at s = 0 == fold.json's ``candidate_val_net_sharpe`` in every fold and == each run's saved
test metrics.json; the mix at s = 1 on test == buy-and-hold VOO's saved metrics.json; the
switches re-traded == P1-2's saved validation scores (every fold) and test rows; the placebo's
unshifted monthly sequences == their switch's test path; VOO's end equity. A blend's two
accounts must cover the same sessions (else it stops). Writes results/final/tables/P1-2c_*.csv.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from common import (
    BLOCK,
    LINEAR,
    METHODS,
    SEED,
    TABLES,
    TEST_KEYS,
    VAL_MODELS,
    VOO_LABEL,
    baseline_val_failures,
    boot_ci,
    differing_from_saved,
    fold_meta,
    fold_scores,
    folds_of,
    load_run,
    model_summaries,
    new_rule_trials,
    out_dir,
    retrade_test,
    retrade_val,
    saved_metrics,
    saved_table,
    test_metrics,
    test_path,
    test_predictions,
    val_accounts,
    val_net_sharpe,
    val_predictions,
    voo_end_equity,
)
from p1_2_vol_switch import (
    BASELINE,
    decisions,
    extended_panel,
    plan_sleeve,
    retrade_switch_test,
    retrade_switch_val,
    signal_inputs,
    sleeve_of,
    states,
    switched,
    test_windows,
    voo_trader,
)

from ml4trading.book import Sleeve, daily_values, run_book
from ml4trading.config import BENCHMARK
from ml4trading.metrics import max_drawdown, sharpe, summarize
from ml4trading.pipeline import window_periods

WORKERS = 4
SWITCHES = ("q67 month", "q80 month")  # the two configurations P1-2 ran on test
CAUSAL_PATH = "causal choice (7 candidates)"  # P1-2's test path name
CAUSAL_MIX = "q80 month"  # the causal path's main pick: its mix is the causal path's control
DRAWS = 60  # random permutations per placebo sequence (and every one of the 79 shifts)
ALWAYS_VOO = "always VOO (mix at s = 1)"
AT_ZERO = "always the model (mix at s = 0)"
#: The two controls of a switch, by kind (``paired``'s ``control_kind``).
MIX, BLEND = "static mix", "cost-free blend"


def mix_name(s: float, config: str) -> str:
    return f"static mix, {100 * s:.2f}% VOO ({config})"


def blend_name(s: float, config: str) -> str:
    return f"frictionless daily blend, {100 * s:.2f}% VOO ({config})"


def blend(model: pd.Series, voo: pd.Series, s: float) -> pd.Series:
    """The cost-free blend's daily returns (module docstring, a): s x VOO alone's ``voo`` +
    (1 - s) x always the model's ``model``, both keyed by session."""
    if not model.index.equals(voo.index):
        raise ValueError("a blend's two accounts cover different sessions")
    return s * voo + (1.0 - s) * model


def voo_shares() -> dict[str, float]:
    """config -> s: the share of validation days its switch holds VOO (module docstring, a)."""
    summ = saved_table("P1-2_val_summary.csv")
    out = {}
    for config in SWITCHES:
        share = summ.loc[summ["config"] == config, "mean_share_days_in_model"].unique()
        if len(share) != 1:
            raise ValueError(f"{config}: the models' shares differ {share}")
        out[config] = 1.0 - float(share[0])
    return out


def saved_states() -> pd.DataFrame:
    """P1-2's states: session x configuration, True on the sessions in the model."""
    return saved_table("P1-2_states.csv").assign(session=lambda d: pd.to_datetime(d["session"]))


def causal_plan(label: str) -> dict[str, str]:
    """P1-2's causal choice of ``label``: fold -> the configuration it deploys."""
    causal = saved_table("P1-2_causal_choice.csv")
    return causal[causal["model"] == label].set_index("fold")["chosen"].to_dict()


# ---------------------------------------------------------------- (a) validation


def val_candidates(shares: dict[str, float]) -> dict[str, tuple[str, object]]:
    """name -> (kind, argument) in reporting order: always the model as the mix at s = 0, the
    two switches, their two mixes."""
    out = {BASELINE: ("mix", 0.0)}
    out |= {c: ("switch", c) for c in SWITCHES}
    out |= {mix_name(s, c): ("mix", s) for c, s in shares.items()}
    return out


def val_controls(shares: dict[str, float]) -> dict[str, tuple[str, float]]:
    """name -> (kind, s), scored beside the candidates but not among them (no trials): VOO
    alone, the mix at s = 1, then the switches' cost-free blends (which blend it)."""
    out = {ALWAYS_VOO: ("mix", 1.0)}
    out |= {blend_name(s, c): ("blend", s) for c, s in shares.items()}
    return out


def voo_weight(book: pd.DataFrame, positions: pd.DataFrame) -> float:
    """The mean over the book's periods of VOO's value at the open / the equity before them."""
    voo = positions[positions["symbol"] == BENCHMARK].set_index("period")
    value = (voo["shares"] * voo["price"]).reindex(book["period"]).fillna(0.0).to_numpy()
    return float(np.mean(value / book["equity_before"].to_numpy())) if len(book) else np.nan


def _val_chunk(task: tuple[str, str, list[str], tuple]) -> list[dict]:
    """Every candidate's and control's validation account of ``folds`` (``val_candidates``,
    ``val_controls``)."""
    label, run, folds, (st, shares) = task
    panel, hold = extended_panel(run), voo_trader()
    rows = []
    for fold in folds:
        window = fold_meta(run, fold)["val"]
        preds = val_predictions(run, fold)
        ret = {}  # s -> the mix's daily returns at s (0: always the model, 1: VOO alone)
        for name, (kind, arg) in (val_candidates(shares) | val_controls(shares)).items():
            if kind == "switch":
                sleeve = sleeve_of(st, arg, window)
                book, _, _, m = retrade_switch_val(run, fold, preds, sleeve)
                share_voo = (
                    float(np.mean(book["period"].isin(set(sleeve)))) if len(book) else np.nan
                )
            elif kind == "mix":
                mix = Sleeve(BENCHMARK, arg, hold)
                book, pos, daily, m = retrade_val(run, fold, panel=panel, sleeve=mix)
                ret[arg] = daily.set_index("session")["ret"]
                share_voo = voo_weight(book, pos)
            else:
                r = blend(ret[0.0], ret[1.0], arg)
                m, share_voo = {"net_sharpe": sharpe(r), "n_days": len(r)}, arg
            rows.append(
                {
                    "model": label,
                    "fold": fold,
                    "config": name,
                    "kind": kind,
                    "voo_fraction": np.nan if kind == "switch" else arg,
                    "val_net_sharpe": val_net_sharpe(m),
                    # switch: days in VOO; mix: mean VOO weight; blend: its weight s
                    "share_in_voo": share_voo,
                    "n_days": m.get("n_days", 0),
                }
            )
    return rows


def switch_val_failures(v: pd.DataFrame) -> list[str]:
    """The switches' re-traded validation scores against P1-2's saved ones, fold by fold."""
    saved = saved_table("P1-2_val_folds.csv").set_index(["model", "fold", "config"])
    got = v[v["kind"] == "switch"].set_index(["model", "fold", "config"])["val_net_sharpe"]
    differ = got != saved.loc[got.index, "val_net_sharpe"]
    return [f"switch val {k} != P1-2's saved score" for k in got.index[differ]]


def paired(v: pd.DataFrame, folds: list[str], shares: dict[str, float]) -> pd.DataFrame:
    """Per model, switch and control (its matched mix, its cost-free blend): the paired fold
    difference switch - control."""
    rows = []
    for label in VAL_MODELS:
        scores = fold_scores(v, label, folds, val_candidates(shares) | val_controls(shares))
        for c, s in shares.items():
            for kind, control in ((MIX, mix_name(s, c)), (BLEND, blend_name(s, c))):
                d = (scores[c] - scores[control]).to_numpy()
                lo, hi = boot_ci(d)
                blo, bhi = boot_ci(d, BLOCK)
                rows.append(
                    {
                        "model": label,
                        "switch": c,
                        "control_kind": kind,
                        "control": control,
                        "voo_fraction": s,
                        "n_folds": len(d),
                        "val_mean_switch": float(scores[c].mean()),
                        "val_mean_control": float(scores[control].mean()),
                        "val_mean_baseline": float(scores[BASELINE].mean()),
                        "diff_switch_minus_control": float(d.mean()),
                        "share_folds_switch_above": float((d > 0).mean()),
                        "diff_ci_lo": lo,
                        "diff_ci_hi": hi,
                        "diff_block_ci_lo": blo,
                        "diff_block_ci_hi": bhi,
                    }
                )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- (a) test


def _test_task(task: tuple[str, str, str, str, object]) -> dict:
    """One test path: a switch (``arg``: its VOO sessions) or a mix (``arg``: s)."""
    label, run, path, kind, arg = task
    if kind == "switch":
        book, pos, daily, m = retrade_switch_test(run, arg)
        share = float(book["period"].isin(set(arg)).mean())
    else:
        mix = Sleeve(BENCHMARK, arg, voo_trader())
        book, pos, daily, m = retrade_test(run, panel=extended_panel(run), sleeve=mix)
        share = voo_weight(book, pos)
    voo_rows = pos[pos["symbol"] == BENCHMARK]
    voo_costs = voo_rows[["entry_spread", "entry_commission", "exit_spread", "exit_commission"]]
    return {
        "model": label,
        "run": run,
        "path": path,
        "kind": kind,
        "voo_fraction": arg if kind == "mix" else np.nan,
        "metrics": m,
        "share_in_voo": share,
        "voo_trading_costs": float(voo_costs.to_numpy().sum()),
        "daily": daily[["session", "equity", "ret"]].assign(model=label, path=path),
    }


def test_tasks(st: pd.DataFrame, shares: dict[str, float], folds: list[str]) -> list[tuple]:
    """``_test_task``'s tasks: always VOO, then per model always the model, the switches, the
    causal path and the mixes."""
    windows = test_windows(folds)
    tasks = [(LINEAR, METHODS[LINEAR], ALWAYS_VOO, "mix", 1.0)]
    for label, run in VAL_MODELS.items():
        tasks.append((label, run, AT_ZERO, "mix", 0.0))
        for c in SWITCHES:
            sleeve = plan_sleeve(st, dict.fromkeys(folds, c), windows)
            tasks.append((label, run, f"switch {c}", "switch", sleeve))
        sleeve = plan_sleeve(st, causal_plan(label), windows)
        tasks.append((label, run, CAUSAL_PATH, "switch", sleeve))
        for c, s in shares.items():
            tasks.append((label, run, mix_name(s, c), "mix", s))
    return tasks


def test_failures(tests: list[dict]) -> list[str]:
    """s = 0 == the run's saved metrics; s = 1 == buy-and-hold VOO's; the switches == P1-2's
    saved test rows (every value of its CSV)."""
    bad = []
    saved = saved_table("P1-2_test.csv").set_index(["model", "path"])
    names = {"switch q67 month": "best validation mean", CAUSAL_PATH: CAUSAL_PATH}
    for t in tests:
        if t["path"] == AT_ZERO and (diff := differing_from_saved(t["run"], t["metrics"])):
            bad.append(f"{t['model']} mix at s = 0 != saved metrics: {diff}")
        if t["path"] == ALWAYS_VOO and (
            diff := differing_from_saved(METHODS[VOO_LABEL], t["metrics"])
        ):
            bad.append(f"mix at s = 1 != buy-and-hold VOO's saved metrics: {diff}")
        if t["path"] in names:
            row = saved.loc[(t["model"], names[t["path"]])]
            diff = [k for k in TEST_KEYS if t["metrics"][k] != row[k]]
            if diff:
                bad.append(f"{t['model']} {t['path']} != P1-2_test.csv: {diff}")
    return bad


def test_table(tests: list[dict], shares: dict[str, float], voo_end: float) -> pd.DataFrame:
    """The reported test paths: per model always the model (its saved metrics), the switches
    and the causal path, the mixes; then buy-and-hold VOO. ``control``: each switch's mix."""
    controls = {f"switch {c}": mix_name(s, c) for c, s in shares.items()}
    controls[CAUSAL_PATH] = mix_name(shares[CAUSAL_MIX], CAUSAL_MIX)
    paths = []  # in a test task's form (``_test_task``)
    for label, run in VAL_MODELS.items():
        paths.append(
            {
                "model": label,
                "path": "always the model (as reported)",
                "kind": "model",
                "metrics": saved_metrics(run),
                "share_in_voo": 0.0,
                "voo_trading_costs": 0.0,
            }
        )
        paths += [
            t for t in tests if t["model"] == label and t["path"] not in (AT_ZERO, ALWAYS_VOO)
        ]
    paths.append(
        {
            "model": VOO_LABEL,
            "path": VOO_LABEL,
            "kind": "benchmark",
            "metrics": saved_metrics(METHODS[VOO_LABEL]),
            "share_in_voo": 1.0,
            "voo_trading_costs": np.nan,
        }
    )
    rows = [
        {"model": t["model"], "path": t["path"], "kind": t["kind"]}
        | {"control": controls.get(t["path"], "")}
        | {"share_in_voo": t["share_in_voo"], "voo_trading_costs": t["voo_trading_costs"]}
        | test_metrics(t["metrics"], voo_end)
        for t in paths
    ]
    return pd.DataFrame(rows)


def test_blend(daily: pd.DataFrame, label: str, s: float) -> tuple[pd.Series, pd.Series]:
    """(daily returns, account value) of ``label``'s cost-free blend at s on test (``blend``
    of the saved test paths always the model and VOO alone, ``daily``: P1-2c_test_daily.csv's
    rows), one $20,000 account."""
    ret = daily.pivot(index="session", columns=["model", "path"], values="ret")
    r = blend(ret[(label, AT_ZERO)], ret[(LINEAR, ALWAYS_VOO)], s)
    capital = load_run(VAL_MODELS[label])[1].capital
    return r, pd.Series(capital * np.cumprod(1 + r.to_numpy()), index=r.index)


def test_blends(daily: pd.DataFrame, shares: dict[str, float], voo_end: float) -> pd.DataFrame:
    """Each switch's cost-free blend on test (``test_blend``): net Sharpe, $ vs VOO, max
    drawdown."""
    rows = []
    for label in VAL_MODELS:
        for c, s in shares.items():
            r, equity = test_blend(daily, label, s)
            rows.append(
                {
                    "model": label,
                    "blend": blend_name(s, c),
                    "voo_fraction": s,
                    "net_sharpe": sharpe(r),
                    "end_equity": float(equity.iloc[-1]),
                    "usd_vs_voo": float(equity.iloc[-1]) - voo_end,
                    "max_drawdown": max_drawdown(equity),
                }
            )
    return pd.DataFrame(rows)


def states_failures(st: pd.DataFrame) -> list[str]:
    """P1-2's states recomputed (``st``) against its saved table, every column and session."""
    saved, cols = saved_states(), ["session", *st.columns]
    same = list(saved.columns) == cols and saved.shape == (len(st), len(cols))
    if same and (st.reset_index().to_numpy() == saved.to_numpy()).all():
        return []
    return ["P1-2's states recomputed != tables/P1-2_states.csv"]


def val_summary(v: pd.DataFrame, folds: list[str], shares: dict[str, float]) -> pd.DataFrame:
    """Per model, each candidate (ranked) and then each control (unranked) against always the
    model (``common.model_summaries``), with its kind, s and mean share in VOO."""
    summ = model_summaries(v, folds, val_candidates(shares), BASELINE)
    ctrl = model_summaries(v, folds, {BASELINE: None} | val_controls(shares), BASELINE)
    ctrl = ctrl[ctrl["config"] != BASELINE].drop(columns="val_rank")
    order = {label: i for i, label in enumerate(VAL_MODELS)}
    summ = pd.concat([summ, ctrl], ignore_index=True)
    summ = summ.sort_values("model", key=lambda m: m.map(order), kind="stable")
    summ["val_rank"] = summ["val_rank"].astype("Int64")
    meta = v.groupby(["model", "config"], sort=False).agg(
        kind=("kind", "first"),
        voo_fraction=("voo_fraction", "first"),
        mean_share_in_voo=("share_in_voo", "mean"),
    )
    summ = summ.join(meta, on=["model", "config"])
    keys = ["model", "config", "kind", "voo_fraction", "mean_share_in_voo"]
    return summ[keys + [c for c in summ.columns if c not in keys]].reset_index(drop=True)


def run_mix(pool) -> list[str]:
    t0 = time.time()
    folds = folds_of(METHODS[LINEAR])
    sessions, sigma = signal_inputs()
    st = states(sessions, decisions(sessions, sigma))
    bad = states_failures(st)
    shares = voo_shares()
    print("s (validation share of days in VOO):", {c: round(s, 6) for c, s in shares.items()})

    inputs = dict.fromkeys(VAL_MODELS.values(), (st, shares))
    v = val_accounts(pool, _val_chunk, folds, inputs)
    print(f"validation accounts done in {time.time() - t0:.0f}s", flush=True)
    bad += baseline_val_failures(v, BASELINE) + switch_val_failures(v)
    v.to_csv(TABLES / "P1-2c_val_folds.csv", index=False)
    summ = val_summary(v, folds, shares)
    summ.to_csv(TABLES / "P1-2c_val_summary.csv", index=False)
    pair = paired(v, folds, shares)
    pair.to_csv(TABLES / "P1-2c_val_paired.csv", index=False)
    mixes = {mix_name(s, c): None for c, s in shares.items()}
    new_rule_trials(mixes, BASELINE).to_csv(TABLES / "P1-2c_trials.csv", index=False)
    print(summ.round(4).to_string(index=False))
    print(pair.round(4).to_string(index=False))

    tests = pool.map(_test_task, test_tasks(st, shares, folds))
    voo_end, failures = voo_end_equity()
    bad += failures + test_failures(tests)
    test = test_table(tests, shares, voo_end)
    test.to_csv(TABLES / "P1-2c_test.csv", index=False)
    daily = pd.concat([t["daily"] for t in tests], ignore_index=True)
    daily = daily[["model", "path", "session", "equity", "ret"]]
    daily.to_csv(TABLES / "P1-2c_test_daily.csv", index=False)
    blend = test_blends(daily, shares, voo_end)
    blend.to_csv(TABLES / "P1-2c_test_blend.csv", index=False)
    print(test.round(4).to_string(index=False))
    print(blend.round(4).to_string(index=False))
    print(f"mix part done in {time.time() - t0:.0f}s")
    return bad


# ---------------------------------------------------------------- (b) the placebo


def month_sequences(st: pd.DataFrame, folds: list[str]) -> tuple[dict, pd.DataFrame]:
    """({(model, path): the 80 test months in the model, True/False}, the causal path's months
    in the model on part of their days)."""
    windows = test_windows(folds)
    seqs, mixed = {}, []
    for label in VAL_MODELS:
        for c in SWITCHES:
            months = [st.loc[lo:hi, c] for lo, hi in windows.values()]
            if any(m.nunique() != 1 for m in months):
                raise ValueError(f"{c}: a month is not decided once")
            seqs[(label, f"switch {c}")] = np.array([bool(m.iloc[0]) for m in months])
        plan = causal_plan(label)
        seq = []
        for f, (lo, hi) in windows.items():
            on = st.loc[lo:hi, plan[f]]
            seq.append(bool(on.mean() > 0.5))
            if on.nunique() > 1:
                mixed.append(
                    {"model": label, "fold": f, "chosen": plan[f], "share_days_in_model": on.mean()}
                )
        seqs[(label, CAUSAL_PATH)] = np.array(seq)
    return seqs, pd.DataFrame(mixed)


def placebo_draws(n_months: int, draws: int) -> list[tuple[str, int, np.ndarray]]:
    """(kind, draw, month index order): the unshifted sequence, every circular shift and
    ``draws`` random permutations (seed ``SEED``)."""
    rng = np.random.default_rng(SEED)
    idx = np.arange(n_months)
    out = [("actual (unshifted)", 0, idx)]
    out += [("circular shift", k, np.roll(idx, k)) for k in range(1, n_months)]
    out += [("random permutation", i, rng.permutation(n_months)) for i in range(1, draws + 1)]
    return out


def _placebo_task(task: tuple) -> dict:
    """One placebo path: VOO on the ``sleeve`` sessions, the model on the rest; only the
    daily-return metrics are computed (``summarize`` without trades or alpha)."""
    label, run, path, kind, draw, sleeve = task
    _, cfg = load_run(run)
    panel = extended_panel(run)
    p, traders = switched(test_predictions(run), sleeve)
    periods = window_periods(panel, test_path(run))
    book, pos = run_book(p, panel, periods, cfg, traders=traders)
    m = summarize(book, cfg.K, None, None, daily_values(book, pos, cfg.K))
    return {
        "model": label,
        "path": path,
        "kind": kind,
        "draw": draw,
        "net_sharpe": m["net_sharpe"],
        "end_equity": m["end_equity"],
        "max_drawdown": m["max_drawdown"],
    }


def percentile(x: np.ndarray, value: float) -> float:
    """The share of ``x`` below ``value``, ties counted half, in percent."""
    return float(100 * ((x < value).mean() + 0.5 * (x == value).mean()))


def run_placebo(pool, draws: int) -> list[str]:
    t0 = time.time()
    folds = folds_of(METHODS[LINEAR])
    st = saved_states().set_index("session")
    month_days = [list(st.loc[lo:hi].index) for lo, hi in test_windows(folds).values()]
    seqs, mixed = month_sequences(st, folds)
    mixed.to_csv(TABLES / "P1-2c_placebo_mixed_months.csv", index=False)
    plan = placebo_draws(len(folds), draws)
    tasks = []
    for (label, path), seq in seqs.items():
        for kind, draw, order in plan:
            placed = seq[order]
            sleeve = [s for i, on in enumerate(placed) if not on for s in month_days[i]]
            tasks.append((label, VAL_MODELS[label], path, kind, draw, sleeve))
    print(f"placebo: {len(tasks)} test paths ({len(plan)} per sequence)", flush=True)
    res = pd.DataFrame(pool.map(_placebo_task, tasks, chunksize=4))
    voo_end, bad = voo_end_equity()
    res["usd_vs_voo"] = res["end_equity"] - voo_end
    res["n_months_in_model"] = [int(seqs[(r.model, r.path)].sum()) for r in res.itertuples()]
    res.to_csv(TABLES / "P1-2c_placebo_draws.csv", index=False)

    actual = saved_table("P1-2c_test.csv").set_index(["model", "path"])
    rows = []
    for (label, path), g in res.groupby(["model", "path"], sort=False):
        a = actual.loc[(label, path)]
        unshifted = g[g["kind"] == "actual (unshifted)"].iloc[0]
        if path != CAUSAL_PATH and unshifted["net_sharpe"] != a["net_sharpe"]:
            bad.append(f"{label} {path}: unshifted placebo != the switch's test path")
        for kind in ("circular shift", "random permutation"):
            x = g[g["kind"] == kind]
            r = {
                "model": label,
                "path": path,
                "placebo": kind,
                "n_draws": len(x),
                "n_months_in_model": int(seqs[(label, path)].sum()),
                "n_months": len(folds),
            }
            for metric in ("net_sharpe", "usd_vs_voo", "max_drawdown"):
                v = x[metric].to_numpy()
                r[f"actual_{metric}"] = float(a[metric])
                r[f"unshifted_{metric}"] = float(unshifted[metric])
                r[f"percentile_{metric}"] = percentile(v, float(a[metric]))
                p5, p50, p95 = np.percentile(v, [5, 50, 95])
                r |= {f"p5_{metric}": p5, f"median_{metric}": p50, f"p95_{metric}": p95}
            rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(TABLES / "P1-2c_placebo.csv", index=False)
    cols = ["model", "path", "placebo", "n_draws", "n_months_in_model", "actual_net_sharpe"]
    cols += ["percentile_net_sharpe", "p5_net_sharpe", "median_net_sharpe", "p95_net_sharpe"]
    cols += ["actual_usd_vs_voo", "percentile_usd_vs_voo", "median_usd_vs_voo"]
    print(summ[cols].round(3).to_string(index=False))
    print(f"placebo done in {time.time() - t0:.0f}s")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=("mix", "placebo", "all"), default="all")
    ap.add_argument("--draws", type=int, default=DRAWS, help="random permutations per sequence")
    args = ap.parse_args()
    out_dir("tables")
    bad = []
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        if args.part in ("mix", "all"):
            bad += run_mix(pool)
        if args.part in ("placebo", "all"):
            bad += run_placebo(pool, args.draws)
    if bad:
        print("IDENTITY CHECKS FAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every identity check passed")


if __name__ == "__main__":
    main()
