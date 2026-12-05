"""R6: power calculations for the trial design, reproduced from the backtest, and adherence.

    python scripts/final/r6_power.py        # a few seconds

Every return is a frozen run's saved daily net (after-cost) return,
runs/report/<run>/backtest/daily.csv's ``ret`` over the test path (2020-01-02 .. 2026-08-28, 1,673
sessions), minus Buy-and-hold VOO's on the same session. For Linear (developed), Hybrid
(developed) and the Linear-or-Hybrid pick (the report's deployed model), beside the ML System
Evaluation's quoted numbers (``QUOTED``):

- the daily excess: its mean and sd (ddof 1);
- the 12-week excess: non-overlapping 60-session windows, under every definition of
  ``SCHEMES`` x ``KINDS`` (where the windows start, what is done with the sessions left over,
  and how a window's excess is measured); mean and sd (ddof 1) over the windows, in points;
- for reference beside the assumed per-account sd, the sd of the account's own 12-week return
  over the windows that reproduce the quoted ones (``QUOTED_WINDOWS``);
- the calendar-time bound T = (z_.975 + z_.80)^2 (sd / mean)^2 of the daily excess, in sessions:
  all users hold one common portfolio, so more users do not average out its day-to-day noise and
  only more sessions can.

Then, from the quoted design values (sigma 17.5 points per account, an assumption; delta 5.0;
1,333 users per group): users per group n = 2 (z_.975 + z_.80)^2 sigma^2 / delta^2 and the
minimum detectable effect MDE = (z_.975 + z_.80) sigma sqrt(2 / n), and the same under adherence
a (``adherence_table``) for a in ``ADHERENCE`` and the pilot's two mean follow rates
(``pilot_follow_rates``), read from P0-3's tables/R4_T4_group.csv and R10's
tables/R10_follow_rates.csv: run after p0_3_pilot.py and r11_3_pilot_tests.py.

Checks (exit 1 if one fails): each run's daily file spans the same 1,673 sessions as VOO's and
gives its saved net Sharpe and end equity (``common.account_returns``), and VOO's end equity is
the quoted one. A quoted number
no definition reproduces is printed and tabled, not patched.

Writes results/final/tables/R6_reproduction.csv and R6_adherence.csv.
"""

from __future__ import annotations

import math
import sys
import time
from statistics import NormalDist

import numpy as np
import pandas as pd
from common import (
    HYBRID,
    LINEAR,
    MAIN_TABLE,
    METHODS,
    PICK,
    TABLES,
    VOO_LABEL,
    account_returns,
    out_dir,
    saved_daily,
    saved_metrics,
    saved_table,
    voo_end_equity,
)
from p0_3_pilot import GROUPS
from r11_3_pilot_tests import FOLLOW_RATES, REPLIED

MODELS = {LINEAR: METHODS[LINEAR], HYBRID: METHODS[HYBRID], PICK: MAIN_TABLE[PICK]}
SESSIONS = 1_673
WINDOW = 60  # 12 weeks of 5 sessions
#: The ML System Evaluation's numbers: (value, decimals quoted). Means and sds in the units of
#: the name; the design values sigma, delta and the 1,333 users are its inputs.
QUOTED = {
    "daily_mean_bp": (8.2, 1),
    "daily_sd_pct": (2.29, 2),
    "window_mean_points": (5.0, 1),
    "window_sd_points": (19.9, 1),
    "users_per_group": (192, 0),
    "mde_points_at_1333": (1.9, 1),
    "calendar_sessions": (6_100, -2),  # "about 6,100 trading days"
    "account_window_sd_points": (17.5, 1),  # the per-account sd, quoted as an assumption
}
SIGMA = 17.5  # per-account sd of the 12-week excess, points (the evaluation's assumption)
DELTA = 5.0  # the effect to detect, points per 12 weeks
USERS = 1_333  # per group, for the MDE
ADHERENCE = (0.25, 0.5, 0.75, 1.0)
PILOT_ROW = "Recommendation group (mean)"
#: The mean F over the participant-sessions with a reply is taken as R10 quotes it, to 0.1 pp
#: (0.860): the decimals of the fraction.
R10_DECIMALS = 3

#: Where the 60-session windows start and what happens to the sessions left over.
SCHEMES = {
    "first session, last window shorter": "from the path's first session; session i is in "
    "window i // 60, so the last window holds the sessions left over",
    "first session, remainder dropped": "from the path's first session; the sessions left over "
    "at the end are dropped",
    "last session, remainder dropped": "ending on the path's last session; the sessions left "
    "over at the start are dropped",
}
#: The window definition (scheme, kind) that reproduces the quoted 5.0 and 19.9; main prints every
#: one that does.
QUOTED_WINDOWS = ("first session, last window shorter", "compounded difference")
#: A window's excess over VOO, from the two daily return series r (account) and v (VOO).
KINDS = {
    "compounded difference": "prod(1 + r) - prod(1 + v)",
    "sum of daily excess": "sum(r - v)",
    "compounded daily excess": "prod(1 + r - v) - 1",
    "relative": "prod(1 + r) / prod(1 + v) - 1",
    "log difference": "sum(log(1 + r)) - sum(log(1 + v))",
}


def z_power(alpha: float = 0.05, power: float = 0.80) -> float:
    """z_(1 - alpha/2) + z_power: a two-sided test of level ``alpha`` with power ``power``."""
    nd = NormalDist()
    return nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)


def users_per_group(sigma: float, effect: float, z: float) -> float:
    """Users per group to detect ``effect`` between two independent groups of accounts whose
    outcome has sd ``sigma``: 2 z^2 sigma^2 / effect^2 (unrounded)."""
    return 2 * z**2 * sigma**2 / effect**2


def mde(n: float, sigma: float, z: float) -> float:
    """The minimum detectable effect with ``n`` users per group: z sigma sqrt(2 / n)."""
    return z * sigma * math.sqrt(2 / n)


def calendar_sessions(mean: float, sd: float, z: float) -> float:
    """Sessions of a common portfolio's daily excess (``mean``, ``sd``) before its mean is
    detectable: z^2 (sd / mean)^2. The users' average carries the common portfolio's whole
    noise, so this bound holds however many users there are."""
    return z**2 * (sd / mean) ** 2


def window_ids(n: int, length: int, scheme: str) -> np.ndarray:
    """Each of ``n`` sessions' window (0, 1, ...; -1 = dropped) under ``scheme`` (``SCHEMES``)."""
    i = np.arange(n)
    if scheme == "first session, last window shorter":
        return i // length
    if scheme == "first session, remainder dropped":
        return np.where(i < n - n % length, i // length, -1)
    if scheme == "last session, remainder dropped":
        rest = n % length
        return np.where(i >= rest, (i - rest) // length, -1)
    raise ValueError(f"unknown scheme {scheme!r}")


def window_excess(r: np.ndarray, v: np.ndarray, ids: np.ndarray, kind: str) -> np.ndarray:
    """Each window's excess of the daily returns ``r`` over ``v`` (``KINDS``), windows from
    ``window_ids`` (-1 left out), in window order."""
    r, v = np.asarray(r, dtype=float), np.asarray(v, dtype=float)
    out = []
    for w in np.unique(ids[ids >= 0]):
        a, b = r[ids == w], v[ids == w]
        if kind == "compounded difference":
            out.append(np.prod(1 + a) - np.prod(1 + b))
        elif kind == "sum of daily excess":
            out.append(np.sum(a - b))
        elif kind == "compounded daily excess":
            out.append(np.prod(1 + a - b) - 1)
        elif kind == "relative":
            out.append(np.prod(1 + a) / np.prod(1 + b) - 1)
        elif kind == "log difference":
            out.append(np.sum(np.log1p(a)) - np.sum(np.log1p(b)))
        else:
            raise ValueError(f"unknown kind {kind!r}")
    return np.array(out)


def reproduces(value: float, quoted: str) -> bool:
    """Whether ``value`` rounds to the quoted number at its quoted decimals."""
    q, decimals = QUOTED[quoted]
    return round(value, decimals) == q


def adherence_table(rates: dict[str, float], t_sessions: float, z: float) -> pd.DataFrame:
    """Per adherence a (``rates``: label -> a), with independent users and the quoted design:
    the ITT effect a delta; users per group to detect it, 2 z^2 sigma^2 / (a delta)^2 (= the
    a = 1 value / a^2: the account's own noise sigma does not shrink with a); the MDE at
    ``USERS`` per group, on the ITT scale (unchanged) and in delta terms (/ a); and the
    common-portfolio bound ``t_sessions``: unchanged in delta units (proportional adherence scales
    the common portfolio's mean and noise alike), and / a^2 if the contrast's common noise does
    not shrink with a."""
    m1 = mde(USERS, SIGMA, z)
    rows = []
    for label, a in rates.items():
        n = users_per_group(SIGMA, a * DELTA, z)
        rows.append(
            {
                "adherence": label,
                "a": a,
                "itt_effect_points": a * DELTA,
                "users_per_group": n,
                "users_per_group_rounded_up": math.ceil(n - 1e-9),
                "users_per_group_192_over_a2": QUOTED["users_per_group"][0] / a**2,
                "mde_itt_points_at_1333": m1,
                "mde_delta_points_at_1333": m1 / a,
                "calendar_sessions_delta_units": t_sessions,
                "calendar_sessions_if_noise_unscaled": t_sessions / a**2,
            }
        )
    return pd.DataFrame(rows)


def pilot_follow_rates() -> tuple[dict[str, float], list[str]]:
    """The pilot's adherence values: the recommendation group's mean F over its 18
    participant-sessions (the mean of the six daily group means in tables/R4_T4_group.csv, as
    applied, three participants each) and over the 15 with a reply (tables/R10_follow_rates.csv,
    as R10 quotes it); failures. Group-level tables only: no participant-level file."""
    if not (TABLES / FOLLOW_RATES).exists():
        raise SystemExit(f"tables/{FOLLOW_RATES} is missing: run r11_3_pilot_tests.py first")
    t = saved_table("R4_T4_group.csv")
    g = t[t["row"] == PILOT_ROW]
    bad = []
    if len(g) != 6 or not (g["n"] == 3).all() or not (g["results"] == "in").all():
        bad.append(f"R4_T4_group.csv: expected 6 sessions of 3 with results, got {len(g)}")
    if (g["pending"] != 0).any():
        bad.append("R4_T4_group.csv: a pending reply in the recommendation group")
    replies = int(g["replies_recorded"].sum())
    if replies != 15:
        bad.append(f"R4_T4_group.csv: {replies} recommendation-group replies, expected 15")
    f_all, d_all = float(g["F"].mean()), float(g["D"].mean())
    print(f"pilot: mean F {f_all:.4f}, mean D {d_all:.4f} over {3 * len(g)} participant-sessions")
    r10 = saved_table(FOLLOW_RATES).set_index(["group", "participant_sessions", "quantity"])
    rate = r10["value"].loc[(GROUPS[0], REPLIED)]
    if rate["n"] != replies:
        bad.append(f"{FOLLOW_RATES}: {rate['n']:g} sessions with a reply, expected {replies}")
    f_replied = round(float(rate["mean_F"]), R10_DECIMALS)
    print(
        f"R10: mean F {rate['mean_F']:.4f}, mean D {rate['mean_D']:.4f} over {replies} with a reply"
    )
    rates = {
        "pilot: mean F, all 18 participant-sessions": f_all,
        "pilot: mean F, 15 with a reply (R10)": f_replied,
    }
    return rates, bad


def daily_returns() -> tuple[dict[str, pd.Series], pd.Series, list[str]]:
    """(model -> its daily net returns, VOO's, failures): each run's saved daily.csv, checked
    against the run's saved metrics (``common.account_returns``) and to span VOO's sessions."""
    bad = []

    def read(label: str, run: str) -> pd.Series:
        r, failures = account_returns(label, saved_daily(run), saved_metrics(run))
        bad.extend(failures)
        return r

    voo = read(VOO_LABEL, METHODS[VOO_LABEL])
    if len(voo) != SESSIONS:
        bad.append(f"VOO: {len(voo)} sessions, expected {SESSIONS}")
    out = {}
    for label, run in MODELS.items():
        r = read(label, run)
        if not r.index.equals(voo.index):
            bad.append(f"{label}: sessions differ from VOO's")
        out[label] = r
    return out, voo, bad


def reproduction(rets: dict[str, pd.Series], voo: pd.Series, z: float) -> pd.DataFrame:
    """One row per (model, quantity, window definition): the value beside the quoted one."""
    rows = []

    def row(label, quantity, definition, value, windows="", excess="", n_windows=None):
        rows.append(
            {
                "model": label,
                "run": MODELS.get(label, ""),
                "quantity": quantity,
                "windows": windows,
                "excess": excess,
                "n_windows": n_windows,
                "definition": definition,
                "value": value,
                "quoted": QUOTED[quantity][0],
                "reproduced": reproduces(value, quantity),
            }
        )

    for label, r in rets.items():
        x = (r - voo).to_numpy()
        mean, sd = x.mean(), x.std(ddof=1)
        row(label, "daily_mean_bp", "mean of ret - VOO's ret", mean * 1e4)
        row(label, "daily_sd_pct", "sd (ddof 1) of ret - VOO's ret", sd * 100)
        for scheme, where in SCHEMES.items():
            ids = window_ids(len(x), WINDOW, scheme)
            for kind, formula in KINDS.items():
                w = window_excess(r.to_numpy(), voo.to_numpy(), ids, kind) * 100
                window = {"windows": scheme, "excess": kind, "n_windows": len(w)}
                definition = f"{where}; {formula}"
                row(label, "window_mean_points", f"mean: {definition}", w.mean(), **window)
                row(
                    label, "window_sd_points", f"sd (ddof 1): {definition}", w.std(ddof=1), **window
                )
        ids = window_ids(len(x), WINDOW, QUOTED_WINDOWS[0])
        own = window_excess(r.to_numpy(), np.zeros(len(x)), ids, "compounded difference") * 100
        definition = "sd (ddof 1) of prod(1 + r) - 1: the account's own 12-week return"
        window = {"windows": QUOTED_WINDOWS[0], "excess": "none", "n_windows": len(own)}
        row(label, "account_window_sd_points", definition, own.std(ddof=1), **window)
        definition = "z^2 (sd / mean)^2 of the daily excess"
        row(label, "calendar_sessions", definition, calendar_sessions(mean, sd, z))
    n = users_per_group(SIGMA, DELTA, z)
    row("design", "users_per_group", "2 z^2 sigma^2 / delta^2, sigma 17.5, delta 5.0", n)
    row("design", "mde_points_at_1333", "z sigma sqrt(2 / n), n 1,333", mde(USERS, SIGMA, z))
    out = pd.DataFrame(rows)
    return out.astype({"n_windows": "Int64"})


def main() -> None:
    t0 = time.time()
    z = z_power()
    print(f"z_.975 + z_.80 = {z:.6f}; squared {z * z:.6f}")
    _, bad = voo_end_equity()
    rets, voo, failures = daily_returns()
    bad += failures
    rep = reproduction(rets, voo, z)

    window = rep[rep["n_windows"].notna() & (rep["excess"] != "none")]
    both = window.groupby(["model", "windows", "excess"], sort=False)["reproduced"].all()
    found = both[both].index.tolist()
    print(f"window definitions reproducing 5.0 and 19.9 ({len(both)} tried): {found}")
    quoted = (rep["windows"] == QUOTED_WINDOWS[0]) & (
        rep["excess"].isin([QUOTED_WINDOWS[1], "none"])
    )
    shown = rep[~rep.index.isin(window.index) | quoted]
    print(shown[["model", "quantity", "value", "quoted", "reproduced"]].round(4).to_string())

    pick = (rep["model"] == PICK) & (rep["quantity"] == "calendar_sessions")
    t_pick = float(rep.loc[pick, "value"].item())
    rates, failures = pilot_follow_rates()
    bad += failures
    adh = adherence_table({f"{a:g}": a for a in ADHERENCE} | rates, t_pick, z)
    print(adh.round(3).to_string(index=False))

    tables = out_dir("tables")
    rep.to_csv(tables / "R6_reproduction.csv", index=False)
    adh.to_csv(tables / "R6_adherence.csv", index=False)
    print(f"runtime {time.time() - t0:.1f}s")
    if bad:
        print("CHECKS FAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every check passed")


if __name__ == "__main__":
    main()
