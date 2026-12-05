"""P0-4: check a month's walk-forward refit of the pilot model against the backtest's calendar,
and compare it with the previous month's.

    python scripts/final/p0_4_refit_check.py <previous month's live run> <new month's live run>

A live run is what scripts/field_eval/recommend.py writes for one session (runs/live/v29_<D>/):
one fold, the month of D. For each run: the fold's windows, its fit end, the fit end the backtest's
own rule gives (``folds.embargoed_end``: the last session before the month start minus
``embargo_days`` sessions) and whether they agree, the universe size and the fold's validation
net Sharpe. Then the overlap of the two universes. Writes results/final/tables/P0-4_refit.csv.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from common import out_dir

from ml4trading.config import RunConfig
from ml4trading.folds import embargoed_end
from ml4trading.periods import nyse_sessions


def describe(run_dir: Path) -> tuple[dict, set[str]]:
    run = json.loads((run_dir / "run.json").read_text())
    cfg = RunConfig.from_dict(run["config"])
    (fold,) = run["folds"]
    fj = json.loads((run_dir / "folds" / fold / "fold.json").read_text())
    universe = set(json.loads((run_dir / "folds" / fold / "universe.json").read_text()))
    boundary = pd.Timestamp(fj["boundary"])
    expected = embargoed_end(
        boundary - pd.Timedelta(days=1), list(nyse_sessions()), cfg.folds.embargo_days
    )
    row = {
        "run": run_dir.name,
        "fold": fold,
        "deploy": " .. ".join(fj["deploy"]),
        "val": " .. ".join(fj["val"]),
        "fit_end": fj["fit_end"],
        "fit_end_by_rule": str(expected.date()),
        "fit_end_matches_rule": fj["fit_end"] == str(expected.date()),
        "n_universe": fj["n_universe"],
        "val_net_sharpe": fj["candidate_val_net_sharpe"][fj["chosen"]],
    }
    return row, universe


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("previous", type=Path)
    ap.add_argument("new", type=Path)
    args = ap.parse_args()
    (prev, u_prev), (new, u_new) = describe(args.previous), describe(args.new)
    for row in (prev, new):
        row["universe_overlap_with_other"] = len(u_prev & u_new)
    new["entered"] = " ".join(sorted(u_new - u_prev))
    new["left"] = " ".join(sorted(u_prev - u_new))
    table = pd.DataFrame([prev, new])
    table.to_csv(out_dir("tables") / "P0-4_refit.csv", index=False)
    print(table.T.to_string(header=False))


if __name__ == "__main__":
    main()
