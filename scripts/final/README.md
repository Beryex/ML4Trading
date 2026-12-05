# Final experiments

One command per table and figure of the final report and slides. Run every command from the
repository root, in the environment of the main README's Install (the `plot` extra included).
Most scripts re-trade the frozen runs' saved predictions without retraining (`common.py` says
how); P1-3 and P2-2 also fit folds, and the demo rebuilds one session's features, as their
docstrings say. Every script's docstring gives its method, checks and outputs in full.

Outputs are git-ignored: a table is `results/final/tables/<name>.csv`; a figure is
`results/final/figures/<name>.png`, drawn from `results/final/tables/<name>.csv`
(`plotstyle.save`); intermediate files go to `runs/final/`. Most scripts check what they
re-trade against the saved runs (their docstrings list the checks) and exit 1 when one fails.

## What the scripts read

- `data/`: the dataset (`DATA.md`), at that path.
- `runs/report/`: the Initial ML Solution's runs, built by `scripts/initial_ml/README.md` (the
  training, the backtests and the causal selection). Read, never written.
- `runs/dev/`, beside `runs/report/` (P1-4 and P2-1 only): the development runs that are the
  causal recipe choice's candidates, and `trials_val_sharpes_all.txt`, the development trials'
  validation Sharpes. They were trained during development with `python -m ml4trading.train`,
  each run's `run.json` holding its configuration; no script here rebuilds them.
- The pilot's folder (the items marked **pilot**): the checkout the field pilot runs in
  (`scripts/field_eval/README.md`), with its git-ignored `data_live/`, `runs/live/` and
  `results/field_eval/`. It holds the participants' decisions and is not distributed.
  `ML4T_PILOT_REPO=<pilot folder>` points the demo, P1-3 and R1 at it; P0-3 takes its
  `results/field_eval` as `--pilot-root` (or `ML4T_PILOT_ROOT`).

The re-trading scripts use 4 worker processes; `ML4T_WORKERS` (default 4) caps the feature
builds'. The times are a laptop's.

## Commands

In this order: a script that reads another's tables comes after it.

### Round 1

**P0-0** · the reported methods re-traded and checked against their saved backtests and
validation scores:

```bash
python scripts/final/p0_0_reproduce.py
```

Tables `P0-0_test_path`, `P0-0_val_folds`, `P0-0_val_summary`.

**P0-1** · square-root price impact when N users follow the recommendations, and two
impact-aware order rules (`--smoke`: a two-fold dry run):

```bash
python scripts/final/p0_1_impact.py [--workers 4]
```

Tables `P0-1_grid`, `P0-1_sensitivity`, `P0-1_capacity`, `P0-1_val_folds`; figure
`F3_impact_capacity`; the liquidity inputs `runs/final/p0_1/liquidity.parquet`.

**P0-2** · the predicted return against the round-trip cost and the impact, over the same names
and days:

```bash
python scripts/final/p0_2_thirteen_bp.py
```

Tables `P0-2_definitions`, `P0-2_g5_reproduction`.

**P0-3 / R4** (**pilot**) · the field pilot: protocol, decision time, follow rate and returns,
by group. Rerun after every pilot day; R10 reuses it:

```bash
python scripts/final/p0_3_pilot.py --pilot-root <pilot folder>/results/field_eval \
    [--as-of "YYYY-MM-DD HH:MM"]
```

Table `R4_T4_group`, figure `F4_pilot_accounts` (group means only) and the sections
`results/final/sections/P0-3.md` and `R4.md`. The per-participant tables go to the git-ignored
`results/final/pilot_private/` only, never to the report.

**P0-4** (**pilot**) · a month's refit of the pilot model against the backtest's fold calendar,
beside the previous month's:

```bash
python scripts/final/p0_4_refit_check.py <pilot folder>/runs/live/v29_<D1> \
    <pilot folder>/runs/live/v29_<D2>
```

Table `P0-4_refit`.

**P0-5** · long-short or long-only, decided on validation, then test once (about 2 minutes):

```bash
python scripts/final/p0_5_long_short.py
```

Tables `P0-5_*`: `val_folds`, `val_paired`, `val_subsets`, `decision`, `short_leg_val`,
`short_leg_test`, `borrow`, `test`, `trials`.

**P0-6** · the test path's account values and net Sharpe by year:

```bash
python scripts/final/p0_6_figures.py
```

Figures `F1_account_value`, `F2_sharpe_by_year`.

**P1-1** · fewer stocks per fold (about 6 minutes):

```bash
python scripts/final/p1_1_fewer_stocks.py
```

Tables `P1-1_*`: `sets`, `val_folds`, `val_summary`, `trials`, `causal_choice`, `test`.

**P1-2** · a volatility switch between the model and VOO (about 4 minutes):

```bash
python scripts/final/p1_2_vol_switch.py
```

Tables `P1-2_*`: `states`, `decisions`, `val_folds`, `val_summary`, `trials`, `causal_choice`,
`test`, `test_by_year`.

**P1-2 controls** · the matched static mix and the timing placebo (after P1-2; `--part all`, the
default, runs both):

```bash
python scripts/final/p1_2_controls.py --part mix                   # about 3 minutes
python scripts/final/p1_2_controls.py --part placebo [--draws 60]  # about 9 minutes
```

Tables `P1-2c_*`: `val_folds`, `val_summary`, `val_paired`, `trials`, `test`, `test_daily`,
`test_blend` (mix); `placebo`, `placebo_draws`, `placebo_mixed_months` (placebo).

**P1-3** (**pilot**) · live-data drift of the pilot model, the half session and the nightly data
changes (`p1_3_checks.py` and `p1_3_inputs.py` are its parts; about 4 minutes from scratch):

```bash
ML4T_PILOT_REPO=<pilot folder> python scripts/final/p1_3_drift.py \
    [--data-live DIR] [--nov-run v29_2026-11-30]
```

Tables `P1-3_*`, figure `P1-3_daily_top10`; caches and `P1-3_tables.md` in `runs/final/drift/`.

**P1-4** · does validation rank configurations the way test does (reads `runs/dev/`; about 3
minutes):

```bash
python scripts/final/p1_4_val_vs_test.py
```

Tables `P1-4_*`: `configurations`, `spearman`, `val_folds`, `rho_by_fold`, `rho_by_overlap`;
figure `F6_val_vs_test`.

**Figures F7-F9** · from the saved tables of P0-5, P1-1, P1-2 and its controls (a few seconds):

```bash
python scripts/final/p1_figures.py
```

Figures `F7_long_short_validation`, `F8_fewer_stocks_validation`, `F9_vol_switch`.

**P2-1** · the deflated Sharpe ratio with every validation-scored trial (after P0-1, P1-1, P1-2
and its controls; reads `runs/dev/`; about 2 minutes). It checks the order-rule variants against
`order_rule_variants/val_<model>.csv` under `--pilot-root` (default `$ML4T_PILOT_ROOT`, else this
repository's `results/field_eval`), which `scripts/field_eval/order_rule_variants_val.py v29` and
`... P3b` write:

```bash
python scripts/final/p2_1_dsr.py [--pilot-root results/field_eval]
```

Tables `P2-1_trials`, `P2-1_dsr`, `P2-1_reproduction`, `P2-1_order_rule_val`; the trial files
`runs/final/p2_1/trials_<set>.txt`.

**P2-2** · how much MRNA's suspect opening print of 2020-02-27 moves the final model (refits the
affected folds into `runs/final/mrna/`):

```bash
python scripts/final/p2_2_mrna.py
```

Tables `P2-2_*`.

**P2-3** · the demo, below.

### Round 2

**R1** (**pilot**) · the pilot's dividend fix, applied offline to a saved copy of the pilot's
`data_live/` (both scripts clone directories with macOS's `cp -c`):

```bash
mkdir -p runs/final/r1
cp -cR <pilot folder>/data_live runs/final/r1/data_live_2026-11-30
ML4T_PILOT_REPO=<pilot folder> python scripts/final/r1_dividends.py \
    --data-live runs/final/r1/data_live_2026-11-30 \
    [--refit-root DIR] [--pred-dirs AS_IS CORRECTED]
python scripts/final/r1_extend_offline.py --pull runs/final/r1/data_live_2026-11-30 \
    --out runs/final/r1/extend_offline
```

`r1_dividends.py` writes the corrected copy `<data-live>_fixed` and tables
`R1_dropped_dividends`, `R1_label_changes`, `R1_changed_labels`, `R1_validation_rescored` and,
with `--refit-root` (where `scripts/field_eval/recommend.py` ran on `<data-live>_fixed`),
`R1_refit_facts` and `R1_refit_book`. `r1_extend_offline.py` runs `extend_data.py` before the fix
(commit 96b56ec, read from git) and after it on a copy of `data/`, writes both into `--out` and
prints their comparison.

**R4** · P0-3 above.

**R5** · the slide figures under the team's method names (after P0-1, P0-6, P1-2, its controls
and F7-F9; about 30 s):

```bash
python scripts/final/r5_slide_figures.py
```

Figures `slides/F1_account_value`, `slides/F2_sharpe_by_year`, `slides/F3_impact_capacity`,
`slides/F9_vol_switch`, each drawn from `tables/slides_<name>.csv`.

### Round 3

**R11-1** · 95% intervals for the test-path comparisons of the main table (after P0-0, P1-2 and
its controls; about 20 s; `--initial-ml-tables` checks the reproduction of the slides' interval
against the Initial ML Solution's table G7, written by `scripts/initial_ml/make_tables.py`;
without it the reproduction is marked not checked):

```bash
python scripts/final/r11_1_test_intervals.py \
    [--initial-ml-tables <Initial ML Solution's tables folder>]
```

Tables `R11-1_methods`, `R11-1_paired`, `R11-1_sensitivity`, `R11-1_slide_interval`.

**R11-2** · intervals for the validation column of the main table (after P1-2, its controls and
P1-4; a few seconds):

```bash
python scripts/final/r11_2_val_intervals.py
```

Tables `R11-2_val_intervals`, `R11-2_val_folds`.

**R7** · the appendix's main table, variants, net Sharpe by year and subsets, from saved outputs
(after P0-0 .. P2-2; about 20 s; `--initial-ml-tables` adds the check against the Initial ML
Solution's tables G1, G1b and G4, written by `scripts/initial_ml/make_tables.py`):

```bash
python scripts/final/r7_results.py [--initial-ml-tables <Initial ML Solution's tables folder>]
```

Tables `R7_main`, `R7_variants`, `R7_by_year`, `R7_subsets`.

**R8** · the counts behind the data description (about 30 s; the live extension's counts need
the pilot's `data_live`, and an earlier night's copy for the revisions between pulls):

```bash
python scripts/final/r8_data_counts.py [--live-dir <pilot folder>/data_live \
    --earlier-pull <an earlier copy of data_live>]
```

Table `R8_counts`.

**R10 and R11-3** (**pilot**) · the finished pilot by group and the recommendation-vs-control
test (after P0-3 has been rerun over every session; a few seconds):

```bash
python scripts/final/p0_3_pilot.py --pilot-root <pilot folder>/results/field_eval
python scripts/final/r11_3_pilot_tests.py --pilot-root <pilot folder>/results/field_eval
```

Sections `R10`, `R11-3`; tables `R11-3_pilot_tests` and `R10_follow_rates` (R10's mean follow
rates, group level).

**R6** · the trial design's power numbers reproduced from the backtest, with adherence (after
R10 and R11-3; a few seconds; the pilot's mean follow rates from P0-3's `R4_T4_group` and R10's
`R10_follow_rates` tables):

```bash
python scripts/final/r6_power.py
```

Tables `R6_reproduction`, `R6_adherence`.

### The results files

```bash
python scripts/final/assemble_results.py --round 1    # or --round 2, --round 3
```

Joins the per-task sections in `results/final/sections/` (each script's or its author's) into
`results/final/RESULTS.md`, `RESULTS_round2.md` or `RESULTS_round3.md`, with the list of
figures and tables that exist.

## Demo

One command rebuilds a session's recommended portfolio from the frozen model and the data, and
renders the recommendation email the field pilot sends for it:

```bash
python scripts/final/demo.py --date 2026-08-27 [--data-dir data] [--capital 20000] \
    [--out results/final/demo/2026-08-27]
```

- **Model**: Linear (developed), the saved fold of the date's month in `runs/report/v29`
  (test months 2020-01 .. 2026-08), loaded, never refitted. A later date needs the pilot's live
  run of its month: `ML4T_PILOT_REPO=<pilot folder>` points at its `runs/live/` and
  `data_live/`. A month with neither stops with a message saying what is needed.
- **Features** from the bars before the date's open only (checked), as
  `scripts/field_eval/recommend.py` builds them for the pilot; **portfolio** by the backtest's
  trader and share sizing on a fresh account, entry price estimated by the previous close.
- **Prints** the checks and the portfolio. The predictions are checked against the run's saved
  ones (same names, each within `common.TOL`, most bit for bit) and so is the portfolio the saved
  ones make; the portfolio's names and sides are checked against the frozen backtest's book on
  that date, or on a pilot date against the pilot's own recommendation.
- **Writes** `portfolio.csv`, `predictions.csv`, `email.html`, `email.txt`, `email.subject` and
  `checks.json` to `--out`.
- **Limits**: about 40 s for a 2020 date and 90 s for a 2026 one with the default 4 worker
  processes (`ML4T_WORKERS`), as the features need the whole pool's whole history. The email
  goes to a placeholder participant and its text assumes the pilot's $20,000 account. The
  backtest's share counts differ from the demo's: its account is not $20,000, it enters at the
  open and it carries the previous session's book.
