"""Field pilot ledger: apply each participant's decisions at the session's 9:30 open, value at the close.

    python scripts/field_eval/ledger.py --date 2026-11-25 [--pilot-dir results/field_eval/pilot]

Inputs (in --pilot-dir):
  decisions/<D>.csv   participant_id,symbol,target_shares[,decision,confidence,reason,submitted_at_et]
                      target_shares is signed (short < 0, flat = 0); only changed stocks are listed.
  roster.csv          participant_id, ... (the participants; git-ignored)
  state/<prev>.json   the previous session's state (absent on day 1: everyone starts with $20,000 cash).
  ../recs/<D>.csv     the engine's book for D -> pseudo participant ENGINE (follows every recommendation).
Output: state/<D>.json with, per participant, cash, positions (shares, open, close, value), equity at
the close, P&L today (close to close; day 1 vs $20,000), total P&L, gross exposure, room = equity - gross,
trades and costs. Prices are the official open and close (SIP daily bar). VOO = $20,000 of VOO bought at day 1's open and held.

Costs as in the backtest: exits pay half of a 4 bp spread, entries none; $0.0035 a share with a $0.35
minimum per order; shorts pay 1 %/yr borrow on their close value, charged per session.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.parse
from pathlib import Path

import pandas as pd
import pandas_market_calendars as mcal

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from extend_data import alpaca_headers, get_json  # noqa: E402

CAPITAL = 20000.0
HALF_SPREAD = 0.0002
PER_SHARE, MIN_ORDER = 0.0035, 0.35
BORROW_PER_SESSION = 0.01 / 252
TZ = "America/New_York"


def open_close(symbols: list[str], day: str, headers: dict) -> dict[str, tuple[float, float]]:
    """The session's official open and close (Alpaca SIP daily bar, raw prices)."""
    if mcal.get_calendar("NYSE").schedule(start_date=day, end_date=day).empty:
        raise SystemExit(f"{day} is not an NYSE session")
    out: dict[str, tuple[float, float]] = {}
    syms = sorted(set(symbols))
    for i in range(0, len(syms), 100):
        # The free SIP feed refuses the last 15 minutes (403), so on the same evening end the
        # query 20 minutes ago rather than at the end of the day.
        end = min(pd.Timestamp(day, tz=TZ) + pd.Timedelta(days=1), pd.Timestamp.now(tz=TZ) - pd.Timedelta(minutes=20))
        q = {"symbols": ",".join(syms[i : i + 100]), "timeframe": "1Day",
             "start": pd.Timestamp(day, tz=TZ).isoformat(), "end": end.isoformat(),
             "adjustment": "raw", "feed": "sip", "limit": 10000}
        while True:
            js = get_json("https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(q), headers)
            for s, b in (js.get("bars") or {}).items():
                for x in b:
                    if pd.Timestamp(x["t"]).tz_convert(TZ).strftime("%Y-%m-%d") == day:
                        out[s] = (float(x["o"]), float(x["c"]))
            if not js.get("next_page_token"):
                break
            q["page_token"] = js["next_page_token"]
    return out


def fresh() -> dict:
    return {"cash": CAPITAL, "positions": {}, "equity": CAPITAL}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", required=True)
    ap.add_argument("--pilot-dir", type=Path, default=ROOT / "results/field_eval/pilot")
    ap.add_argument("--env-file", type=Path, default=None)
    args = ap.parse_args()
    D, P = args.date, args.pilot_dir
    (P / "state").mkdir(exist_ok=True)

    prev_files = sorted(f for f in (P / "state").glob("*.json") if f.stem < D)
    prev = json.loads(prev_files[-1].read_text()) if prev_files else {}
    people = [r["participant_id"] for r in csv.DictReader(open(P / "roster.csv"))]

    targets: dict[str, dict[str, int]] = {p: {} for p in people}
    meta: dict[str, list] = {p: [] for p in people}
    dfile = P / "decisions" / f"{D}.csv"
    if dfile.exists():
        for r in csv.DictReader(open(dfile)):
            if r.get("symbol"):
                targets[r["participant_id"]][r["symbol"].upper()] = int(r["target_shares"])
            meta[r["participant_id"]].append(r)
    else:
        print(f"note: no {dfile.name}: every participant keeps yesterday's positions", file=sys.stderr)

    # ENGINE follows the recommended book exactly: target book, everything else flat.
    rec = ROOT / "results/field_eval/recs" / f"{D}.csv"
    eng_prev = prev.get("ENGINE", fresh())
    if rec.exists():
        book = {r["symbol"]: int(float(r["shares"])) for r in csv.DictReader(open(rec))}
        targets["ENGINE"] = {**{s: 0 for s in eng_prev["positions"]}, **book}
    else:
        targets["ENGINE"] = {}
    people_all = people + ["ENGINE"]

    syms = {"VOO"}
    for p in people_all:
        syms |= set(prev.get(p, fresh())["positions"]) | set(targets[p])
    px = open_close(sorted(syms), D, alpaca_headers(args.env_file))
    missing = sorted(s for s in syms if s not in px)
    if missing:
        print(f"warning: no bars on {D} for {missing}; their orders are skipped", file=sys.stderr)

    out = {"date": D}
    for p in people_all:
        st = json.loads(json.dumps(prev.get(p, fresh())))
        start_eq = st["equity"]
        pos = {s: v["shares"] for s, v in st["positions"].items()}
        trades, costs = [], 0.0
        for s, tgt in targets[p].items():
            cur = pos.get(s, 0)
            q = tgt - cur
            if q == 0 or s not in px:
                continue
            o = px[s][0]
            exit_sh = min(abs(q), abs(cur)) if cur * q < 0 else 0  # shares that reduce the position
            c = max(MIN_ORDER, PER_SHARE * abs(q)) + HALF_SPREAD * exit_sh * o
            st["cash"] -= q * o + c
            costs += c
            pos[s] = tgt
            trades.append({"symbol": s, "shares": q, "price": o, "cost": round(c, 2)})
        borrow = sum(-n * px[s][1] for s, n in pos.items() if n < 0 and s in px) * BORROW_PER_SESSION
        st["cash"] -= borrow
        costs += borrow
        positions = {}
        for s, n in sorted(pos.items()):
            if n == 0:
                continue
            o, c = px.get(s, (float("nan"), st["positions"].get(s, {}).get("close", float("nan"))))
            positions[s] = {"shares": n, "open": o, "close": c, "value": round(n * c, 2)}
        eq = st["cash"] + sum(v["value"] for v in positions.values())
        gross = sum(abs(v["value"]) for v in positions.values())
        out[p] = {
            "cash": round(st["cash"], 2),
            "positions": positions,
            "equity": round(eq, 2),
            "pnl_today": round(eq - start_eq, 2),
            "pnl_total": round(eq - CAPITAL, 2),
            "gross": round(gross, 2),
            "room": round(max(eq - gross, 0.0), 2),
            "trades": trades,
            "costs_today": round(costs, 2),
            "decisions": meta.get(p, []),
        }
    v = prev.get("VOO")
    if v is None:
        sh = CAPITAL / px["VOO"][0]
        v = {"shares": sh, "equity": CAPITAL}
    eq = v["shares"] * px["VOO"][1]
    out["VOO"] = {"shares": v["shares"], "equity": round(eq, 2), "pnl_today": round(eq - v["equity"], 2),
                  "pnl_total": round(eq - CAPITAL, 2)}
    (P / "state" / f"{D}.json").write_text(json.dumps(out, indent=1))
    for p in people_all + ["VOO"]:
        print(p, "equity", out[p]["equity"], "pnl_today", out[p]["pnl_today"])


if __name__ == "__main__":
    main()
