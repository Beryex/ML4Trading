"""R8: the counts behind the report's data description (DATA.md describes the rest).

    python scripts/final/r8_data_counts.py [--live-dir <the pilot's data_live>]
        [--earlier-pull <an earlier night's data_live>]        # about 30 seconds

Reads, never writes: data/ (the dataset), and, if given, ``--live-dir`` (the field pilot's
extended dataset, scripts/field_eval/extend_data.py's output: data/ plus Alpaca's 30-minute bars
and cash dividends after the dataset's last session) and ``--earlier-pull`` (an earlier night's
data_live, to count how a later pull revises bars already pulled). Writes
results/final/tables/R8_counts.csv: one row per (part, item), its value and a note.

- The pool: universe.json's 500 + 50 drop-outs + 2 ETFs, and MANIFEST.json's files and
  corrections.
- Sessions: the dataset's, against the NYSE calendar (pandas_market_calendars): its sessions and
  early closes. A session's expected bars are its regular 30-minute bars, 13, or 7 on an early
  close (``expected_bars``).
- Bars, per symbol (``coverage``): late starts and early ends, sessions inside a symbol's own
  first-to-last span with no bar (missing sessions), sessions with fewer bars than the calendar's
  (missing bars) or more, and the integrity checks of ``integrity``.
- Dividends: rows, symbols, ex-dates, one row per (symbol, ex-date), the size of div_ret.
- The live extension (``--live-dir``): the bars appended after each symbol's last dataset bar
  (sessions, bars, coverage as above), the dataset's own rows (unchanged but for the split
  rescales extend_data records), the overlap check and volume rescale (live_extension.json), the
  dividends appended and the query's counts; with ``--earlier-pull``, the bars both pulls hold
  that the later one changed (``pull_revisions``).

Checks (exit 1 if one fails): every symbol of universe.json has a bar file; the dataset's
sessions are the NYSE calendar's; data_live's dataset rows equal data/'s, or data/'s rescaled
exactly as live_extension.json records; data_live's dividends begin with data/'s, unchanged.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from common import DATA, ROOT, out_dir

from ml4trading.config import TIMEZONE

OHLC = ["open", "high", "low", "close"]
GROUPS = ("top 500", "drop-outs", "ETFs")


def expected_bars(start, end) -> pd.Series:
    """The NYSE sessions from ``start`` to ``end`` (tz-naive dates) -> their regular 30-minute
    bars: 13, or 7 on an early close."""
    sched = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    bars = ((sched["market_close"] - sched["market_open"]).dt.total_seconds() // 1800).astype(int)
    idx = pd.DatetimeIndex(sched.index).normalize()
    return pd.Series(bars.to_numpy(), index=idx.tz_localize(None) if idx.tz else idx)


def coverage(ts: pd.Series, expected: pd.Series) -> dict:
    """One symbol's bar starts ``ts`` (tz-aware) against the calendar ``expected``
    (``expected_bars``): its bars, first and last session, the calendar sessions inside that span
    without a bar (missing sessions), the sessions with fewer bars than expected (short) and the
    bars they lack, the sessions with more (extra) and the bars over, sessions off the calendar,
    bar starts off the 30-minute grid or outside 09:30..15:30, and duplicated starts. No bars:
    first and last are NaT, every count 0."""
    local = ts.dt.tz_convert(TIMEZONE)
    day = local.dt.tz_localize(None).dt.normalize()
    per = day.value_counts().sort_index()
    first, last = (per.index[0], per.index[-1]) if len(per) else (pd.NaT, pd.NaT)
    span = expected[(expected.index >= first) & (expected.index <= last)]
    want = span.reindex(per.index)
    gap = want - per
    minute = local.dt.hour * 60 + local.dt.minute
    return {
        "bars": len(ts),
        "first": first,
        "last": last,
        "sessions": len(per),
        "missing_sessions": int((~span.index.isin(per.index)).sum()),
        "short_sessions": int((gap > 0).sum()),
        "missing_bars": int(gap.clip(lower=0).sum()),
        "extra_sessions": int((gap < 0).sum()),
        "extra_bars": int((-gap).clip(lower=0).sum()),
        "off_calendar_sessions": int(want.isna().sum()),
        "off_grid_bars": int(((minute % 30 != 0) | (minute < 570) | (minute > 930)).sum()),
        "duplicate_bars": int(ts.duplicated().sum()),
    }


def integrity(bars: pd.DataFrame) -> dict:
    """Counts of bars with a missing value, a price at or below zero, zero volume, or a high
    below the open, close or low (or a low above the open or close)."""
    p = bars[OHLC]
    return {
        "bars_with_missing_value": int(bars[[*OHLC, "volume"]].isna().any(axis=1).sum()),
        "bars_with_price_at_or_below_zero": int((p <= 0).any(axis=1).sum()),
        "bars_with_zero_volume": int((bars["volume"] <= 0).sum()),
        "bars_with_inconsistent_ohlc": int(
            (
                (p["high"] < p[["open", "close", "low"]].max(axis=1))
                | (p["low"] > p[["open", "close"]].min(axis=1))
            ).sum()
        ),
    }


def pull_revisions(earlier: pd.DataFrame, later: pd.DataFrame) -> dict:
    """Two pulls' bars of one symbol (ts and OHLCV), over the same window: the bars both hold,
    those only one holds, and per field the bars whose value the later pull changed, with the
    changed bars' starts."""
    m = earlier.merge(later, on="ts", how="outer", suffixes=("_a", "_b"), indicator=True)
    both = m[m["_merge"] == "both"]
    changed = np.zeros(len(both), dtype=bool)
    out = {
        "bars_in_both": len(both),
        "only_earlier": int((m["_merge"] == "left_only").sum()),
        "only_later": int((m["_merge"] == "right_only").sum()),
    }
    for c in [*OHLC, "volume"]:
        diff = (both[f"{c}_a"] != both[f"{c}_b"]).to_numpy()
        out[f"changed_{c}"] = int(diff.sum())
        changed |= diff
    out["changed_ts"] = both.loc[changed, "ts"].tolist()
    out["volume_rel_change"] = (both["volume_b"] / both["volume_a"] - 1)[changed].tolist()
    return out


def rescale(bars: pd.DataFrame, r: float) -> pd.DataFrame:
    """``bars`` as extend_data rescales a source symbol for a later split: prices x r,
    volume / r."""
    out = bars.copy()
    out[OHLC] = out[OHLC] * r
    out["volume"] = out["volume"] / r
    return out


class Table:
    """The rows of R8_counts.csv."""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, part: str, item: str, value, note: str = "") -> None:
        self.rows.append({"part": part, "item": item, "value": value, "note": note})

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.rows)


def spread(x: pd.Series) -> str:
    return f"median {x.median():,.0f}, min {x.min():,.0f}, max {x.max():,.0f}"


def names(s: pd.Series, limit: int = 12) -> str:
    s = list(s)
    return ", ".join(s[:limit]) + (f" (+{len(s) - limit})" if len(s) > limit else "")


def listing(frame: pd.DataFrame, column: str, fmt=str) -> str:
    """SYMBOL value, ... over ``frame``'s rows."""
    pairs = zip(frame["symbol"], frame[column], strict=True)
    return ", ".join(f"{s} {fmt(v)}" for s, v in pairs)


def date_of(ts) -> str:
    return str(ts.date())


def read_bars(data_dir: Path, sym: str) -> pd.DataFrame:
    return pd.read_parquet(Path(data_dir) / "bars_30min" / f"{sym}.parquet")


def dataset_counts(t: Table, data_dir: Path) -> list[str]:
    """The pool, sessions, bars, missing data and dividends of the dataset; failures."""
    u = json.loads((data_dir / "universe.json").read_text())
    man = json.loads((data_dir / "MANIFEST.json").read_text())
    group, bad = pool_counts(t, u, man)
    cal = expected_bars("2015-12-01", "2026-09-30")
    bad += bar_counts(t, data_dir, group, man, cal)
    dividend_counts(t, pd.read_parquet(data_dir / "dividends.parquet"), cal, len(group))
    return bad


def pool_counts(t: Table, u: dict, man: dict) -> tuple[dict[str, str], list[str]]:
    """(symbol -> its group, failures) of the pool: universe.json ``u`` and MANIFEST.json
    ``man``."""
    bad = []
    top, drop, etfs = u["symbols"][:500], u["symbols"][500:], u["etfs"]
    if drop != u["dropouts"] or len(u["symbols"]) != 550:
        bad.append("universe.json: symbols is not the 500 followed by the 50 drop-outs")
    group = (
        {s: GROUPS[0] for s in top} | {s: GROUPS[1] for s in drop} | {s: GROUPS[2] for s in etfs}
    )
    t.add("pool", "symbols", len(group), "500 + 50 drop-outs + 2 ETFs (universe.json)")
    t.add("pool", "top 500", len(top), f"market-cap order on {u['as_of']} (universe.json as_of)")
    t.add("pool", "drop-outs", len(drop), f"market cap as of {u['dropouts_market_cap_as_of']}")
    t.add("pool", "ETFs", len(etfs), ", ".join(etfs))
    t.add("pool", "learned models' pool", len(top) + len(drop), "the ETFs are features only")
    t.add("pool", "MANIFEST.json files", len(man["files"]), "552 bar files + dividends + universe")
    t.add("pool", "corrected scale breaks", len(man["corrections"]), ", ".join(man["corrections"]))
    return group, bad


def bar_counts(t: Table, data_dir: Path, group: dict, man: dict, cal: pd.Series) -> list[str]:
    """The sessions, bars, missing data and integrity of every symbol of ``group`` against the
    calendar ``cal`` (``expected_bars``); failures."""
    rows, sessions, integ, bad = [], set(), {}, []
    for sym, g in group.items():
        path = data_dir / "bars_30min" / f"{sym}.parquet"
        if not path.exists():
            bad.append(f"{sym}: no bar file")
            continue
        bars = pd.read_parquet(path)
        c = coverage(bars["ts"], cal)
        sessions.update(bars["ts"].dt.tz_localize(None).dt.normalize().unique())
        for k, v in integrity(bars).items():
            integ[k] = integ.get(k, 0) + v
        if c["bars"] != man["files"][f"bars_30min/{sym}.parquet"]["rows"]:
            bad.append(f"{sym}: rows differ from MANIFEST.json")
        rows.append({"symbol": sym, "group": g} | c)
    cov = pd.DataFrame(rows)
    sess = pd.DatetimeIndex(sorted(sessions))
    window = cal[(cal.index >= sess[0]) & (cal.index <= sess[-1])]
    if not sess.equals(window.index):
        bad.append("the dataset's sessions are not the NYSE calendar's")
    first, last = sess[0], sess[-1]
    t.add("sessions", "first session", str(first.date()))
    t.add("sessions", "last session", str(last.date()))
    t.add("sessions", "sessions", len(sess), "every NYSE session in the window, no other")
    t.add("sessions", "full sessions (13 bars)", int((window == 13).sum()), "09:30-16:00 ET")
    half = window[window == 7]
    t.add(
        "sessions",
        "early closes (7 bars)",
        len(half),
        "13:00 ET: " + names(pd.Series(half.index.strftime("%Y-%m-%d")), 30),
    )
    full_history = int(window.sum())
    t.add("bars", "bars", int(cov["bars"].sum()), "30-minute bars, regular session")
    t.add("bars", "bars of a full-history symbol", full_history, "13 x full + 7 x early closes")
    for g in GROUPS:
        x = cov[cov["group"] == g]
        t.add("bars", f"bars per symbol, {g}", spread(x["bars"]), f"{int(x['bars'].sum()):,} bars")
    late = cov[cov["first"] > first]
    early = cov[cov["last"] < last]
    for g in GROUPS:
        x = late[late["group"] == g]
        t.add(
            "missing",
            f"late starts (first bar after {first.date()}), {g}",
            len(x),
            names(x.sort_values("first")["symbol"], 8),
        )
    for g in GROUPS:
        x = cov[(cov["group"] == g) & (cov["first"] == first) & (cov["last"] == last)]
        x = x[x["missing_sessions"] == 0]
        t.add(
            "missing",
            f"full span, no missing session, {g}",
            len(x),
            f"first bar {first.date()}, last {last.date()}; "
            f"{int((x['short_sessions'] == 0).sum())} of them with every bar",
        )
    t.add(
        "missing",
        "early ends",
        len(early),
        "last bar before the last session: " + listing(early, "last", date_of),
    )
    gaps = cov[cov["missing_sessions"] > 0].sort_values("missing_sessions", ascending=False)
    big = gaps[gaps["missing_sessions"] >= 3]
    t.add(
        "missing",
        "symbols with a missing session",
        len(gaps),
        f"{int(gaps['missing_sessions'].sum()):,} symbol-sessions without a bar inside the "
        "symbol's own first-to-last span",
    )
    t.add(
        "missing",
        "symbols missing 3 or more sessions",
        len(big),
        listing(big, "missing_sessions"),
    )
    short = cov[cov["short_sessions"] > 0]
    n_sym_sess = int(cov["sessions"].sum())
    t.add("missing", "symbol-sessions", n_sym_sess, "sessions with at least one bar, all symbols")
    t.add(
        "missing",
        "short symbol-sessions",
        int(cov["short_sessions"].sum()),
        f"fewer bars than the calendar's; {len(short)} symbols; "
        f"{cov['short_sessions'].sum() / n_sym_sess:.2%} of symbol-sessions",
    )
    expected_present = int(cov["bars"].sum() + cov["missing_bars"].sum() - cov["extra_bars"].sum())
    t.add(
        "missing",
        "missing bars in short sessions",
        int(cov["missing_bars"].sum()),
        f"{cov['missing_bars'].sum() / expected_present:.2%} of the calendar's bars on the "
        "symbol-sessions present; most in: "
        + listing(cov.nlargest(5, "missing_bars"), "missing_bars", "{:,}".format),
    )
    extra = cov[cov["extra_sessions"] > 0]
    t.add(
        "missing",
        "symbol-sessions with more bars than the calendar's",
        int(cov["extra_sessions"].sum()),
        "early closes with bars after 13:00: " + listing(extra, "extra_sessions"),
    )
    for k in ("off_calendar_sessions", "off_grid_bars", "duplicate_bars"):
        t.add("integrity", k.replace("_", " "), int(cov[k].sum()))
    for k, v in integ.items():
        t.add("integrity", k.replace("_", " "), v)
    return bad


def dividend_counts(t: Table, d: pd.DataFrame, cal: pd.Series, n_symbols: int) -> None:
    """The dataset's dividends ``d`` (dividends.parquet), against the calendar ``cal``."""
    ex = pd.to_datetime(d["ex_date"])
    t.add("dividends", "rows", len(d), "one cash-dividend return per (symbol, ex-date)")
    t.add("dividends", "symbols with a dividend", d["symbol"].nunique(), f"of {n_symbols}")
    t.add("dividends", "ex-dates", f"{ex.min().date()} .. {ex.max().date()}")
    t.add(
        "dividends",
        "rows repeating a (symbol, ex-date)",
        int(d.duplicated(["symbol", "ex_date"]).sum()),
    )
    t.add("dividends", "ex-dates off the session calendar", int((~ex.isin(cal.index)).sum()))
    q = d["div_ret"].quantile([0.5, 0.9]).to_numpy()
    t.add(
        "dividends",
        "div_ret",
        f"median {q[0]:.3%}, p90 {q[1]:.3%}, max {d['div_ret'].max():.1%}",
        f"{int((d['div_ret'] > 0.05).sum())} above 5%, {int((d['div_ret'] <= 0).sum())} at or "
        "below 0",
    )
    nv = d[(d["symbol"] == "NVDA") & (ex.dt.year == 2016)]
    t.add(
        "dividends",
        "NVDA 2016 entries",
        len(nv),
        f"summing to {nv['div_ret'].sum():+.1%} (DATA.md's example of the noisy estimated series)",
    )


def extend_data_overlap_start() -> str:
    """extend_data.py's OVERLAP_START (this checkout's scripts/field_eval)."""
    path = ROOT / "scripts" / "field_eval" / "extend_data.py"
    spec = importlib.util.spec_from_file_location("extend_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OVERLAP_START


def live_counts(t: Table, live: Path, data_dir: Path, earlier: Path | None) -> list[str]:
    """The live extension's bars, overlap check, rescales and dividends; failures."""
    bad = []
    u = json.loads((data_dir / "universe.json").read_text())
    symbols = u["symbols"] + u["etfs"]
    man = json.loads((live / "MANIFEST.json").read_text())["live_extension"]
    info = json.loads((live / "live_extension.json").read_text())
    per = pd.DataFrame(info["symbols"]).T
    t.add("live", "source", man["source"], "scripts/field_eval/extend_data.py")
    t.add("live", "pull end", man["end"], "the last pull's --end (MANIFEST.json live_extension)")

    rows, last_ts, old_ok, rescaled, added_days = [], {}, 0, {}, set()
    cal = expected_bars("2026-08-01", man["end"])
    for sym in symbols:
        old, new = read_bars(data_dir, sym), read_bars(live, sym)
        last_ts[sym] = old["ts"].max()
        kept = new[new["ts"] <= last_ts[sym]].reset_index(drop=True)
        r = per.loc[sym].get("rescaled_source_by")
        if kept.equals(old):
            old_ok += 1
        elif (
            pd.notna(r)
            and kept["ts"].equals(old["ts"])
            and np.allclose(kept[[*OHLC, "volume"]], rescale(old, r)[[*OHLC, "volume"]], rtol=1e-12)
        ):
            rescaled[sym] = r
        else:
            bad.append(f"{sym}: data_live's dataset rows differ from data/'s")
        added = new[new["ts"] > last_ts[sym]]
        added_days.update(added["ts"].dt.tz_localize(None).dt.normalize().unique())
        c = coverage(added["ts"], cal)
        rows.append({"symbol": sym} | c | integrity(added))
    cov = pd.DataFrame(rows)
    data_end = max(last_ts.values()).tz_localize(None).normalize()
    live_cal = cal[cal.index > data_end]
    has = cov[cov["bars"] > 0]
    after = sorted(d for d in added_days if d > data_end)
    t.add(
        "live",
        "sessions added",
        len(after),
        f"{after[0].date()} .. {after[-1].date()}; "
        f"{len(live_cal)} NYSE sessions after {data_end.date()}",
    )
    t.add(
        "live",
        "early closes added",
        int((live_cal == 7).sum()),
        names(pd.Series(live_cal[live_cal == 7].index.strftime("%Y-%m-%d"))),
    )
    t.add("live", "bars added", int(cov["bars"].sum()), "after each symbol's last dataset bar")
    t.add(
        "live",
        "bars added per symbol",
        spread(cov["bars"]),
        f"every bar of the {len(live_cal)} sessions: {int(live_cal.sum())}",
    )
    none = cov[cov["bars"] == 0]
    t.add("live", "symbols without Alpaca bars", len(none), names(none["symbol"]))
    before = has[has["first"] <= data_end]
    t.add(
        "live",
        "symbols given the dataset's last session from Alpaca",
        len(before),
        "their dataset bars end a session earlier: " + names(before["symbol"]),
    )
    ended = has[has["last"] < live_cal.index[-1]]
    t.add(
        "live",
        "symbols whose bars stop before the pull's end",
        len(ended),
        listing(ended, "last", date_of),
    )
    t.add("live", "missing sessions in the added bars", int(has["missing_sessions"].sum()))
    short = has[has["short_sessions"] > 0].sort_values("short_sessions", ascending=False)
    t.add(
        "live",
        "short symbol-sessions in the added bars",
        int(has["short_sessions"].sum()),
        f"{int(has['missing_bars'].sum())} bars missing: " + listing(short, "short_sessions"),
    )
    for k in (
        "extra_sessions",
        "off_grid_bars",
        "duplicate_bars",
        "bars_with_missing_value",
        "bars_with_price_at_or_below_zero",
        "bars_with_zero_volume",
        "bars_with_inconsistent_ohlc",
    ):
        t.add("live", f"added bars: {k.replace('_', ' ')}", int(has[k].sum()))
    t.add("live", "dataset rows unchanged", old_ok, f"of {len(symbols)} symbols")
    t.add(
        "live",
        "dataset rows rescaled for a split after the dataset",
        len(rescaled),
        ", ".join(f"{s} x {r:g}" for s, r in rescaled.items()) + " (prices; volume / r)",
    )
    overlap_counts(t, per, cal, data_end)
    bad += live_dividend_counts(t, data_dir, live, info["dividends"])
    if earlier is not None:
        revision_counts(t, earlier, live, symbols, data_end)
    return bad


def overlap_counts(t: Table, per: pd.DataFrame, cal: pd.Series, data_end: pd.Timestamp) -> None:
    """extend_data's overlap check of the dataset's last sessions (``per``: live_extension.json's
    per-symbol rows), on the calendar ``cal``."""
    start = extend_data_overlap_start()
    ov_cal = cal[(cal.index >= pd.Timestamp(start)) & (cal.index <= data_end)]
    ok = per[per.get("status").isna()] if "status" in per else per
    num = ok.apply(pd.to_numeric, errors="coerce")
    t.add(
        "live overlap",
        "window",
        f"{start} .. {data_end.date()}",
        f"{len(ov_cal)} sessions, {int(ov_cal.sum())} bars; extend_data.OVERLAP_START",
    )
    t.add(
        "live overlap", "symbols checked", len(num), f"overlap bars {spread(num['overlap_bars'])}"
    )
    cm = num["close_match_0.1pct"]
    worst = cm.nsmallest(3)
    t.add(
        "live overlap",
        "share of overlap closes within 0.1%",
        f"median {cm.median():.3f}, min {cm.min():.3f}",
        f"{int((cm < 1).sum())} symbols below "
        "1; lowest " + ", ".join(f"{s} {v:.3f}" for s, v in worst.items()),
    )
    cr = num["median_ratio"]
    t.add(
        "live overlap",
        "median Alpaca / dataset close",
        f"median {cr.median():.4f}, min {cr.min():.4f}, max {cr.max():.4f}",
        "a ratio more than 2% from 1 rescales the dataset's rows (a later split)",
    )
    vr = num["volume_ratio_median"]
    t.add(
        "live overlap",
        "median Alpaca / dataset volume",
        f"median {vr.median():.3f}, min {vr.min():.3f}, max {vr.max():.3f}",
        "the appended bars' volume is divided by it, per symbol",
    )


def live_dividend_counts(t: Table, data_dir: Path, live: Path, di: dict) -> list[str]:
    """The dividends data_live appends to data/'s, and the query's counts (``di``:
    live_extension.json's dividends); failures."""
    bad = []
    dd = pd.read_parquet(data_dir / "dividends.parquet")
    dl = pd.read_parquet(live / "dividends.parquet")
    if not dl.iloc[: len(dd)].reset_index(drop=True).equals(dd):
        bad.append("data_live's dividends do not begin with data/'s")
    app = dl.iloc[len(dd) :]
    ex = pd.to_datetime(app["ex_date"])
    months = ex.dt.strftime("%Y-%m").value_counts().sort_index()
    t.add(
        "live dividends",
        "appended",
        len(app),
        f"ex-dates {ex.min().date()} .. "
        f"{ex.max().date()}, {app['symbol'].nunique()} symbols; per month "
        + ", ".join(f"{m} {n}" for m, n in months.items()),
    )
    t.add(
        "live dividends",
        "rows repeating a (symbol, ex-date)",
        int(dl.duplicated(["symbol", "ex_date"]).sum()),
        "dataset and appended rows together",
    )
    q = di["query"]
    t.add(
        "live dividends",
        "query",
        f"process dates {q['start']} .. {q['end']}",
        f"widened: {q['widened']}; {q['fetched_processed_after_pull_end']} fetched dividends "
        "processed after the pull's end",
    )
    for k in (
        "fetched",
        "in_dataset",
        "ex_on_or_before_dataset_end",
        "ex_after_pull_end",
        "no_ex_date",
        "kept",
        "no_previous_close",
        "summed_into_one_row",
        "appended",
    ):
        t.add("live dividends", k.replace("_", " "), di[k], "live_extension.json")
    return bad


def revision_counts(t: Table, earlier: Path, later: Path, symbols, data_end) -> None:
    """The bars after the dataset's end that both pulls hold, and what the later pull changed."""
    ends = [
        json.loads((p / "MANIFEST.json").read_text())["live_extension"]["end"]
        for p in (earlier, later)
    ]
    lo, hi = data_end + pd.Timedelta(days=1), pd.Timestamp(ends[0]) + pd.Timedelta(days=1)
    counts, changed_ts, rel = {}, [], []
    for sym in symbols:
        win = []
        for path in (earlier, later):
            b = read_bars(path, sym)
            naive = b["ts"].dt.tz_localize(None)
            win.append(b[(naive >= lo) & (naive < hi)])
        got = pull_revisions(*win)
        changed_ts += got.pop("changed_ts")
        rel += got.pop("volume_rel_change")
        for k, v in got.items():
            counts[k] = counts.get(k, 0) + v
    t.add(
        "live revisions",
        "pulls compared",
        f"{ends[0]} vs {ends[1]}",
        f"pull ends; bars {lo.date()} .. {ends[0]}",
    )
    for k, v in counts.items():
        t.add("live revisions", k.replace("_", " "), v)
    when = pd.DatetimeIndex(changed_ts)
    days = pd.Series(when.date).value_counts().sort_index()
    t.add(
        "live revisions",
        "changed bars",
        len(when),
        "sessions: "
        + ", ".join(f"{d} {n}" for d, n in days.items())
        + f"; {int((when.strftime('%H:%M') == '15:30').sum())}"
        " of them the 15:30 bar",
    )
    if len(rel):
        rel = pd.Series(rel).abs()
        t.add(
            "live revisions",
            "changed volume, relative",
            f"median {rel.median():.1e}, max {rel.max():.1%}",
            f"{int((rel > 0.01).sum())} bars above 1%",
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=DATA)
    ap.add_argument("--live-dir", type=Path, default=None, help="the pilot's data_live (read only)")
    ap.add_argument(
        "--earlier-pull",
        type=Path,
        default=None,
        help="an earlier night's data_live (read only), needs --live-dir",
    )
    args = ap.parse_args()
    t0 = time.time()
    t = Table()
    bad = dataset_counts(t, args.data_dir)
    if args.live_dir is not None:
        bad += live_counts(t, args.live_dir, args.data_dir, args.earlier_pull)
    out = t.frame()
    out.to_csv(out_dir("tables") / "R8_counts.csv", index=False)
    for r in out.fillna("").itertuples(index=False):
        print(f"{r.part} | {r.item} | {r.value}" + (f" | {r.note}" if r.note else ""))
    print(f"runtime {time.time() - t0:.0f}s")
    if bad:
        print("CHECKS FAILED:\n  " + "\n  ".join(bad))
        sys.exit(1)
    print("every check passed")


if __name__ == "__main__":
    main()
