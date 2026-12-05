"""R1: extend_data.py's main, before the fix (commit 96b56ec) and after it, run offline on a clone
of the dataset with Alpaca replaced by a saved pull: the bars both write must be identical (the
fix touches only the dividends), and their dividends must be the pull's as it is (before) and the
corrected set (after).

    .venv/bin/python scripts/final/r1_extend_offline.py \
        --pull runs/final/r1/data_live_2026-11-30 --out runs/final/r1/extend_offline

The saved pull is a clone of the pilot's data_live (read only). Its bars from OVERLAP_START on
stand in for Alpaca's answer to the bar query (in the overlap week they are the dataset's own
bars, so every ratio is 1, except for the symbols the pull rescaled for a split); the
dividends it appended stand in for the corporate-actions answer, as rates (div_ret x the
previous session's close). Both versions run main() unchanged, with only the network calls
replaced, on a clone of the dataset (``--out``/src), into ``--out``/before and ``--out``/after.
The symbols the pull had no Alpaca bars for get none here either.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BASE = "96b56ec"
TZ = "America/New_York"


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def saved_answers(pull: Path, dataset: Path, overlap_start: str):
    """(bars as fetch_bars returns them, dividends as rates) from the saved pull."""
    u = json.loads((pull / "universe.json").read_text())
    report = json.loads((pull / "live_extension.json").read_text())["symbols"]
    lo = pd.Timestamp(overlap_start, tz=TZ)
    frames, closes = [], {}
    for sym in list(u["symbols"]) + list(u["etfs"]):
        b = pd.read_parquet(pull / "bars_30min" / f"{sym}.parquet")
        if len(b):
            d = b["ts"].dt.tz_localize(None).dt.normalize()
            closes[sym] = b.groupby(d)["close"].last()
        b = b[b["ts"] >= lo]
        if len(b) == 0 or report[sym].get("status") == "no alpaca bars":
            continue  # as in the pull: Alpaca has no bars of these (over-the-counter) names
        frames.append(b.assign(symbol=sym))
    bars = pd.concat(frames, ignore_index=True)[
        ["symbol", "ts", "open", "high", "low", "close", "volume"]
    ]
    bars["volume"] = bars["volume"].astype(float)
    src = pd.read_parquet(dataset / "dividends.parquet")
    added = pd.read_parquet(pull / "dividends.parquet").iloc[len(src) :]
    rates = []
    for r in added.itertuples():
        lc = closes[r.symbol]
        prev = float(lc[lc.index < r.ex_date].iloc[-1])
        rates.append((r.symbol, r.ex_date.strftime("%Y-%m-%d"), r.div_ret * prev))
    divs = pd.DataFrame(rates, columns=["symbol", "ex_date", "rate"])
    return bars.sort_values(["symbol", "ts"]).reset_index(drop=True), divs


def run(mod, bars, divs, src: Path, dst: Path, end: str, with_dates: bool) -> None:
    """``mod``'s main() with the network replaced by the saved answers."""
    answer = divs.assign(payable_date=None, process_date=None) if with_dates else divs
    mod.alpaca_headers = lambda env_file=None: {}
    mod.fetch_bars = lambda symbols, start, end, headers: bars[bars["symbol"].isin(symbols)].copy()
    mod.fetch_dividends = lambda symbols, start, end, headers: answer.copy()
    argv = sys.argv
    sys.argv = ["extend_data.py", "--src", str(src), "--dst", str(dst), "--end", end]
    try:
        mod.main()
    finally:
        sys.argv = argv


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pull", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dataset", type=Path, default=ROOT / "data")
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # a real directory, never the dataset itself: main() clones --src, and cp -R would copy a
    # symlinked --src as a link (its writes would then land in the dataset)
    src = out / "src"
    if not src.exists():
        subprocess.run(["cp", "-cR", f"{args.dataset.resolve()}/", str(src)], check=True)
    old_path = out / f"extend_data_{BASE}.py"
    old_path.write_text(
        subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{BASE}:scripts/field_eval/extend_data.py"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
    )
    old = _load(old_path, "extend_data_before")
    new = _load(ROOT / "scripts" / "field_eval" / "extend_data.py", "extend_data_after")
    end = json.loads((args.pull / "MANIFEST.json").read_text())["live_extension"]["end"]
    bars, divs = saved_answers(args.pull, src, old.OVERLAP_START)
    print(f"saved answers: {len(bars)} bars, {len(divs)} dividends; end {end}", flush=True)
    print("--- before", flush=True)
    run(old, bars, divs, src, out / "before", end, with_dates=False)
    print("--- after", flush=True)
    run(new, bars, divs, src, out / "after", end, with_dates=True)

    u = json.loads((src / "universe.json").read_text())
    same, same_as_pull = 0, 0
    syms = list(u["symbols"]) + list(u["etfs"])
    for sym in syms:
        a = pd.read_parquet(out / "before" / "bars_30min" / f"{sym}.parquet")
        b = pd.read_parquet(out / "after" / "bars_30min" / f"{sym}.parquet")
        p = pd.read_parquet(args.pull / "bars_30min" / f"{sym}.parquet")
        same += a.equals(b)
        same_as_pull += b.equals(p)
    print(
        f"bars: before == after for {same} of {len(syms)} symbols; == the pull for {same_as_pull}"
    )
    ref = pd.read_parquet(src / "dividends.parquet")
    pulled = pd.read_parquet(args.pull / "dividends.parquet")
    for tag in ("before", "after"):
        d = pd.read_parquet(out / tag / "dividends.parquet")
        head_ok = d.iloc[: len(ref)].reset_index(drop=True).equals(ref)
        added = d.iloc[len(ref) :]
        held = pd.MultiIndex.from_frame(ref[["symbol", "ex_date"]])
        dup = int(pd.MultiIndex.from_frame(added[["symbol", "ex_date"]]).isin(held).sum())
        print(
            f"dividends {tag}: dataset rows first and unchanged {head_ok}; appended {len(added)}, "
            f"repeating a dataset (symbol, ex-date) {dup}, ex-dates "
            f"{added['ex_date'].min().date()} .. {added['ex_date'].max().date()}"
        )
        if tag == "before":
            # several rows can share a (symbol, ex-date): compare the sorted rows
            key = ["symbol", "ex_date", "div_ret"]
            a = added.sort_values(key).reset_index(drop=True)
            b = pulled.iloc[len(ref) :].sort_values(key).reset_index(drop=True)
            same_keys = a[["symbol", "ex_date"]].equals(b[["symbol", "ex_date"]])
            gap = (a["div_ret"] - b["div_ret"]).abs().max()
            print(
                f"  before vs the pull's appended rows: same (symbol, ex-date) rows {same_keys}, "
                f"max |div_ret diff| {gap:.2e}"
            )
    fixed = args.pull.with_name(args.pull.name + "_fixed") / "dividends.parquet"
    if fixed.exists():
        f = pd.read_parquet(fixed).iloc[len(ref) :]
        a = pd.read_parquet(out / "after" / "dividends.parquet").iloc[len(ref) :]
        m = a.merge(f, on=["symbol", "ex_date"], how="outer", indicator=True)
        gap = (m["div_ret_x"] - m["div_ret_y"]).abs().max()
        print(
            f"after vs r1_dividends.py's corrected set: rows {len(a)} / {len(f)}, both "
            f"{int((m['_merge'] == 'both').sum())}, max |div_ret diff| {gap:.2e}"
        )
    info = json.loads((out / "after" / "live_extension.json").read_text())["dividends"]
    print("after: live_extension.json dividends =", json.dumps(info))
    manifest = json.loads((out / "after" / "MANIFEST.json").read_text())
    print("after: MANIFEST live_extension =", json.dumps(manifest["live_extension"]))


if __name__ == "__main__":
    main()
