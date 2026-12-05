"""Extend the dataset past its last session with Alpaca SIP 30-minute bars, for the field pilot.

    python scripts/field_eval/extend_data.py --src data --dst data_live [--end YYYY-MM-DD]

Credentials: ALPACA_API_KEY and ALPACA_SECRET_KEY from the environment, or from a KEY=VALUE file
given with --env-file. <dst> holds licensed data: it is git-ignored (data_*/) and stays local.

- Copies <src> to <dst> (APFS clone), never touches <src>.
- Fetches split-adjusted SIP 30-min bars 2026-08-03 .. end for every symbol, keeps regular-session
  bars (start 09:30..15:30 ET), and appends the bars after the source's last session.
- Overlap check (2026-08-03 .. 2026-08-31): per symbol, median Alpaca/source close ratio and the
  share of bars whose close matches within 0.1 %. A ratio far from 1 means a split after 08-31
  (Alpaca adjusts to today): the source rows are rescaled by it (price x r, volume / r).
- Cash dividends come from Alpaca corporate actions. Its start/end filter on the process date,
  which for a cash dividend is the payment date, weeks after the ex-date, so the query covers
  process dates from DIV_QUERY_BEFORE before the source's last session to DIV_QUERY_AFTER after
  the pull's end, and select_dividends keeps a dividend only if its ex-date is after the source's
  last session and no later than the pull's end and the source does not already hold its
  (symbol, ex-date); a record without a valid ex-date or a numeric rate is dropped and counted,
  never fatal. div_ret = rate / previous session's last close; dividends sharing a
  (symbol, ex-date) are summed into one row, as in the source.
- Writes <dst>/live_extension.json (per-symbol overlap stats, rescales, row counts, the dividend
  query and its counts) and a fresh MANIFEST.json for <dst>.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

TZ = "America/New_York"
OVERLAP_START = "2026-08-24"
#: The corporate-actions query's window around the ex-dates wanted. Alpaca's start/end select on
#: process_date (the docs: "The corporate actions are sorted by their process_date"; its example
#: cash dividend has process_date = payable_date, two weeks after the ex-date), and a query ending
#: on the pull's date returned dividends with ex-dates up to two to four weeks earlier and none
#: since. AFTER: a payment up to a year after the ex-date is still fetched (most US dividends are
#: paid within weeks of it; Brazilian ADRs' have come up to about nine months later). BEFORE: a
#: distribution of 25 % of the price or more goes ex the day after it is paid.
DIV_QUERY_BEFORE = pd.Timedelta(days=14)
DIV_QUERY_AFTER = pd.Timedelta(days=366)


def alpaca_headers(env_file: Path | None = None) -> dict:
    env = dict(os.environ)
    if env_file is not None:
        for line in open(env_file):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.strip().split("=", 1)
                env[k] = v.strip().strip('"').strip("'")
    missing = [k for k in ("ALPACA_API_KEY", "ALPACA_SECRET_KEY") if not env.get(k)]
    if missing:
        raise SystemExit(f"set {' and '.join(missing)} in the environment or pass --env-file")
    return {
        "APCA-API-KEY-ID": env["ALPACA_API_KEY"],
        "APCA-API-SECRET-KEY": env["ALPACA_SECRET_KEY"],
    }


N_429 = 0


def get_json(url: str, headers: dict, tries: int = 200) -> dict:
    """The key is shared with other jobs that keep its 200/min budget near 0: retry 429s
    patiently (2-10 s), give up only on other errors after 5 tries."""
    global N_429
    other = 0
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers=headers)
            return json.load(urllib.request.urlopen(req, timeout=60))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                N_429 += 1
                time.sleep(0.5 + 0.5 * (i % 4))
                continue
            other += 1
            if other >= 5:
                raise
            time.sleep(5)
        except Exception:
            other += 1
            if other >= 5:
                raise
            time.sleep(5)
    raise RuntimeError(f"gave up after {tries} tries: {url[:120]}")


def fetch_bars(symbols: list[str], start: str, end: str, headers: dict) -> pd.DataFrame:
    """Regular-session bars only: one request series per (NYSE session, 100-symbol chunk), so
    Alpaca's ~400-bar pages carry no extended/overnight bars; 4 threads."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import pandas_market_calendars as mcal

    sched = mcal.get_calendar("NYSE").schedule(start_date=start[:10], end_date=end[:10])
    end_cap = pd.Timestamp(end)
    days = [
        (r.market_open, min(r.market_close - pd.Timedelta(minutes=1), end_cap))
        for r in sched.itertuples()
        if r.market_open < end_cap
    ]
    chunks = [symbols[i : i + 100] for i in range(0, len(symbols), 100)]
    tasks = [(c, o, e) for (o, e) in days for c in chunks]
    rows, lock, done = [], threading.Lock(), [0]

    def run(task):
        chunk, o, e = task
        token, got = None, []
        while True:
            q = {
                "symbols": ",".join(chunk),
                "timeframe": "30Min",
                "start": o.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "end": e.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "adjustment": "split",
                "feed": "sip",
                "limit": 10000,
            }
            if token:
                q["page_token"] = token
            r = get_json(
                "https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(q), headers
            )
            for sym, bars in (r.get("bars") or {}).items():
                for b in bars:
                    got.append((sym, b["t"], b["o"], b["h"], b["l"], b["c"], b["v"]))
            token = r.get("next_page_token")
            if not token:
                break
        with lock:
            rows.extend(got)
            done[0] += 1
            if done[0] % 25 == 0 or done[0] == len(tasks):
                print(
                    f"bars: {done[0]}/{len(tasks)} tasks ({len(days)} sessions), {len(rows)} bars, "
                    f"{N_429} x 429",
                    flush=True,
                )

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(run, tasks))
    df = pd.DataFrame(rows, columns=["symbol", "t", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(TZ).astype(f"datetime64[us, {TZ}]")
    hm = df["ts"].dt.hour * 60 + df["ts"].dt.minute
    df = df[(hm >= 9 * 60 + 30) & (hm <= 15 * 60 + 30)]
    df["volume"] = df["volume"].astype(float)
    df = df.drop(columns="t").drop_duplicates(["symbol", "ts"]).sort_values(["symbol", "ts"])
    return df.reset_index(drop=True)


def as_rate(value) -> float:
    """A corporate-actions record's rate as a float; NaN if it is missing or not a number
    (query_dividends skips and counts such a dividend)."""
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return float("nan")


def fetch_dividends(symbols: list[str], start: str, end: str, headers: dict) -> pd.DataFrame:
    """Every cash dividend of ``symbols`` whose process date is in [start, end]: symbol, ex_date,
    rate (NaN if the record's is missing or not a number), and the payable and process dates
    (for the log)."""
    rows = []
    for i in range(0, len(symbols), 50):
        token = None
        while True:
            q = {
                "symbols": ",".join(symbols[i : i + 50]),
                "types": "cash_dividend",
                "start": start,
                "end": end,
                "limit": 1000,
            }
            if token:
                q["page_token"] = token
            r = get_json(
                "https://data.alpaca.markets/v1/corporate-actions?" + urllib.parse.urlencode(q),
                headers,
            )
            for d in (r.get("corporate_actions") or {}).get("cash_dividends", []):
                rows.append(
                    (
                        d["symbol"],
                        d.get("ex_date"),  # select_dividends drops a dividend without one
                        as_rate(d.get("rate")),  # query_dividends skips a NaN one
                        d.get("payable_date"),
                        d.get("process_date"),
                    )
                )
            token = r.get("next_page_token")
            if not token:
                break
    cols = ["symbol", "ex_date", "rate", "payable_date", "process_date"]
    return pd.DataFrame(rows, columns=cols).drop_duplicates(["symbol", "ex_date", "rate"])


def select_dividends(
    fetched: pd.DataFrame, known: pd.DataFrame, after: pd.Timestamp, until: pd.Timestamp
) -> tuple[pd.DataFrame, dict]:
    """The fetched dividends to append to a dataset whose last session is ``after``, in a pull
    that ends on ``until`` (both dates): those whose ex-date is in (after, until] and whose
    (symbol, ex-date) the dataset (``known``) does not already hold. Returns the kept rows
    (ex_date as a date, sorted by symbol and ex-date) and the counts: every fetched row is in
    exactly one of in_dataset (checked first), ex_on_or_before_dataset_end, ex_after_pull_end,
    no_ex_date (none, or one that is not a date) and kept."""
    after, until = pd.Timestamp(after).normalize(), pd.Timestamp(until).normalize()
    ex = pd.to_datetime(fetched["ex_date"], errors="coerce").dt.normalize()
    pairs = pd.MultiIndex.from_arrays([fetched["symbol"].astype(str), ex])
    held = pd.MultiIndex.from_arrays(
        [known["symbol"].astype(str), pd.to_datetime(known["ex_date"]).dt.normalize()]
    )
    in_dataset = np.asarray(pairs.isin(held))
    early = ~in_dataset & (ex <= after).to_numpy()
    late = ~in_dataset & (ex > until).to_numpy()
    missing = ex.isna().to_numpy()
    keep = ~(in_dataset | early | late | missing)
    kept = (
        fetched[keep]
        .assign(ex_date=ex[keep])
        .sort_values(["symbol", "ex_date"], kind="stable")
        .reset_index(drop=True)
    )
    counts = {
        "fetched": len(fetched),
        "in_dataset": int(in_dataset.sum()),
        "ex_on_or_before_dataset_end": int(early.sum()),
        "ex_after_pull_end": int(late.sum()),
        "no_ex_date": int(missing.sum()),
        "kept": len(kept),
        "latest_kept_ex_date": str(kept["ex_date"].max().date()) if len(kept) else None,
    }
    return kept, counts


def dividend_rows(kept: pd.DataFrame, last_close: dict) -> tuple[pd.DataFrame, int]:
    """symbol, ex_date, div_ret of the kept dividends (``select_dividends``): rate over the
    symbol's last close of the session before the ex-date (``last_close``: per symbol, closes
    indexed by session date), the dividends of one (symbol, ex-date) summed. A dividend whose
    symbol has no session on or after its ex-date, or none before it, is left out; the second
    value counts them."""
    out, no_price = [], 0
    for row in kept.itertuples():
        lc = last_close.get(row.symbol)
        ex = pd.Timestamp(row.ex_date)
        prev = None if lc is None or ex > lc.index.max() else lc[lc.index < ex]
        if prev is None or len(prev) == 0:
            no_price += 1
            continue
        out.append((row.symbol, ex, row.rate / float(prev.iloc[-1])))
    rows = pd.DataFrame(out, columns=["symbol", "ex_date", "div_ret"])
    rows = rows.groupby(["symbol", "ex_date"], as_index=False, sort=True)["div_ret"].sum()
    return rows, no_price


def query_dividends(
    symbols: list[str], after: pd.Timestamp, end: pd.Timestamp, headers: dict
) -> tuple[pd.DataFrame, dict]:
    """The dividends ``select_dividends`` chooses from: process dates from DIV_QUERY_BEFORE before
    ``after`` (the source's last session) to DIV_QUERY_AFTER past ``end`` (the pull's end), and
    the query's record. Should Alpaca refuse that end date (a 4xx answer), the query ends on
    ``end`` as it did before the widening, with a WARNING: the ex-date selection still holds, but
    dividends not yet paid are then missing. A dividend whose rate is missing or not a finite
    number is skipped and counted (bad_rate)."""
    start = (after - DIV_QUERY_BEFORE).strftime("%Y-%m-%d")
    query = {
        "filters_on": "process_date",
        "start": start,
        "end": (end + DIV_QUERY_AFTER).strftime("%Y-%m-%d"),
        "widened": True,
        "dataset_last_session": after.strftime("%Y-%m-%d"),
        "pull_end": end.strftime("%Y-%m-%d"),
    }
    try:
        fetched = fetch_dividends(symbols, start, query["end"], headers)
    except urllib.error.HTTPError as e:
        if not 400 <= e.code < 500:
            raise
        print(
            f"WARNING: corporate actions refused end={query['end']} (HTTP {e.code}); querying "
            f"to {query['pull_end']} instead, so dividends paid after it are missing",
            flush=True,
        )
        query.update(end=query["pull_end"], widened=False, refused=f"HTTP {e.code}")
        fetched = fetch_dividends(symbols, start, query["end"], headers)
    bad = ~np.isfinite(fetched["rate"].to_numpy(float))
    query["bad_rate"] = int(bad.sum())
    fetched = fetched[~bad]
    proc = pd.to_datetime(fetched["process_date"], errors="coerce")
    query["fetched_process_dates"] = (
        f"{proc.min().date()} .. {proc.max().date()}" if proc.notna().any() else None
    )
    query["fetched_processed_after_pull_end"] = int((proc > end).sum())
    return fetched, query


def dividend_log(info: dict) -> list[str]:
    """The extend log's dividend lines (``info``: live_extension.json's "dividends")."""
    q = info["query"]
    return [
        f"dividends: query process_date {q['start']} .. {q['end']} "
        f"({'widened' if q['widened'] else 'NOT widened: ' + q['refused']}); fetched "
        f"{info['fetched']} and skipped {q['bad_rate']} without a numeric rate, process dates "
        f"{q['fetched_process_dates']}, "
        f"{q['fetched_processed_after_pull_end']} processed after the pull's end {q['pull_end']}",
        f"dividends: dropped {info['in_dataset']} already in the dataset, "
        f"{info['ex_on_or_before_dataset_end']} with ex-date on or before "
        f"{q['dataset_last_session']}, {info['ex_after_pull_end']} with ex-date after "
        f"{q['pull_end']}, {info['no_ex_date']} without a valid ex-date; kept {info['kept']} "
        f"(latest ex-date {info['latest_kept_ex_date']}); "
        f"{info['no_previous_close']} without a previous close; appended "
        f"{info['appended']} rows ({info['summed_into_one_row']} summed into a same-day row), "
        f"latest ex-date {info['latest_appended_ex_date']}",
    ]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("data"))
    ap.add_argument("--dst", type=Path, default=Path("data_live"))
    ap.add_argument("--end", default=pd.Timestamp.now(tz=TZ).strftime("%Y-%m-%d"))
    ap.add_argument("--env-file", type=Path, default=None)
    args = ap.parse_args()
    src, dst = args.src, args.dst
    if dst.exists():
        shutil.rmtree(dst)
    try:  # an APFS clone on macOS costs no disk space; a plain copy elsewhere
        subprocess.run(["cp", "-cR", str(src), str(dst)], check=True, capture_output=True)
    except (subprocess.CalledProcessError, FileNotFoundError):
        shutil.copytree(src, dst)

    u = json.loads((src / "universe.json").read_text())
    symbols = list(u["symbols"]) + list(u["etfs"])
    headers = alpaca_headers(args.env_file)
    end_utc = (pd.Timestamp(args.end, tz=TZ) + pd.Timedelta(hours=20)).tz_convert("UTC")
    end_utc = min(end_utc, pd.Timestamp.now(tz="UTC") - pd.Timedelta(minutes=16))
    new = fetch_bars(
        symbols, f"{OVERLAP_START}T00:00:00Z", end_utc.strftime("%Y-%m-%dT%H:%M:%SZ"), headers
    )

    report, last_close = {}, {}
    src_last_session = None
    for sym in symbols:
        old = pd.read_parquet(src / "bars_30min" / f"{sym}.parquet")
        a = new[new["symbol"] == sym].drop(columns="symbol")
        info = {"src_rows": len(old)}
        if len(old) == 0 or len(a) == 0:
            info["status"] = "no alpaca bars" if len(a) == 0 else "empty source"
            report[sym] = info
            continue
        last_ts = old["ts"].max()
        src_last_session = (
            last_ts.normalize()
            if src_last_session is None
            else max(src_last_session, last_ts.normalize())
        )
        ov = old[old["ts"] >= pd.Timestamp(OVERLAP_START, tz=TZ)].merge(
            a, on="ts", suffixes=("_s", "_a")
        )
        ratio = float(np.median(ov["close_a"] / ov["close_s"])) if len(ov) else float("nan")
        info.update(overlap_bars=len(ov), median_ratio=ratio)
        r = 1.0
        if len(ov) and abs(ratio - 1) > 0.02:  # a split (or ratio change) after the source ends
            r = ratio
            for c in ("open", "high", "low", "close"):
                old[c] = old[c] * r
            old["volume"] = old["volume"] / r
            info["rescaled_source_by"] = r
            ov = old[old["ts"] >= pd.Timestamp(OVERLAP_START, tz=TZ)].merge(
                a, on="ts", suffixes=("_s", "_a")
            )
        if len(ov):
            rel = (ov["close_a"] / ov["close_s"] - 1).abs()
            info["close_match_0.1pct"] = float((rel < 1e-3).mean())
            info["close_absdev_median"] = float(rel.median())
            info["volume_ratio_median"] = float(
                np.median(ov["volume_a"] / ov["volume_s"].replace(0, np.nan))
            )
        add = a[a["ts"] > last_ts].copy()
        vr = info.get("volume_ratio_median")
        # Alpaca's SIP volume, rescaled to the dataset vendor's volume definition
        if vr is not None and np.isfinite(vr) and vr > 0:
            add["volume"] = add["volume"] / vr
            info["volume_rescaled_by"] = 1 / vr
        out = (
            pd.concat([old, add[old.columns]], ignore_index=True)
            .sort_values("ts")
            .reset_index(drop=True)
        )
        out.to_parquet(dst / "bars_30min" / f"{sym}.parquet", index=False)
        info.update(added_rows=len(add), new_last_ts=str(out["ts"].max()))
        report[sym] = info
        # previous-session last close for dividend returns
        out["d"] = out["ts"].dt.tz_localize(None).dt.normalize()
        last_close[sym] = out.groupby("d")["close"].last()

    divs = pd.read_parquet(src / "dividends.parquet")
    after = src_last_session.tz_localize(None)
    nd, query = query_dividends(symbols, after, pd.Timestamp(args.end), headers)
    kept, div_counts = select_dividends(nd, divs, after, pd.Timestamp(args.end))
    add, no_price = dividend_rows(kept, last_close)
    div_counts.update(
        no_previous_close=no_price,
        summed_into_one_row=len(kept) - no_price - len(add),
        appended=len(add),
        latest_appended_ex_date=str(add["ex_date"].max().date()) if len(add) else None,
    )
    if len(add):
        add["ex_date"] = add["ex_date"].astype(divs["ex_date"].dtype)
        divs = pd.concat([divs, add], ignore_index=True)
    divs.to_parquet(dst / "dividends.parquet", index=False)
    dividend_info = {"query": query, **div_counts}

    manifest = json.loads((src / "MANIFEST.json").read_text())
    manifest["live_extension"] = {
        "source": "Alpaca SIP 30Min, adjustment=split",
        "end": args.end,
        "dividends_added": len(add),
        "dividend_query": query,
        "volume_rescaled_to_source": True,
    }
    for rel in list(manifest["files"]):
        p = dst / rel
        manifest["files"][rel] = {
            "rows": len(pd.read_parquet(p)) if p.suffix == ".parquet" else None,
            "sha256": sha256(p),
        }
    (dst / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (dst / "live_extension.json").write_text(
        json.dumps(
            {
                "symbols": report,
                "dividends_added": len(add),
                "dividends": dividend_info,
                "volume_rescaled": True,
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    st = pd.DataFrame(report).T
    print(
        "symbols:", len(st), "| no alpaca bars:", int((st.get("status") == "no alpaca bars").sum())
    )
    print(
        "rescaled:",
        {k: v.get("rescaled_source_by") for k, v in report.items() if "rescaled_source_by" in v},
    )
    m = pd.to_numeric(st["close_match_0.1pct"], errors="coerce")
    print(
        f"overlap close-match share: median {m.median():.3f}, p10 {m.quantile(0.1):.3f}, "
        f"min {m.min():.3f}"
    )
    print("worst 8:", m.nsmallest(8).round(3).to_dict())
    added = pd.to_numeric(st["added_rows"], errors="coerce")
    print(
        f"added rows per symbol: median {added.median():.0f}, min {added.min():.0f}, "
        f"max {added.max():.0f}"
    )
    for line in dividend_log(dividend_info):
        print(line)
    print("dividends added:", len(add))


if __name__ == "__main__":
    main()
