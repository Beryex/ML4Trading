"""Build the pilot's daily emails: the recommendations (or "none" for the control group) on top, the
participant's account (P&L, positions, room for new trades) in the middle, and a reply form with a
filled-in example at the bottom. Participants answer by replying to the email.

    python scripts/field_eval/build_mail.py results/field_eval/recs/<D>.csv results/field_eval/pilot/sent/<D> \
        [--state results/field_eval/pilot/state/<previous session>.json] [--notes notes.json] \
        [--roster results/field_eval/pilot/roster.csv]

Writes <pid>.html, <pid>.txt, <pid>.subject and <pid>.to for every participant. The roster (git-ignored,
it holds names and email addresses) has the columns participant_id, first_name, group, stratum, email,
self; self = 1 marks the sender's own account. Outside participants get a short introduction on day 1,
and team members in the control group are asked not to reproduce the model.
"""
import argparse, csv, html, json, datetime as dt
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DAY1 = "2026-11-27"

def day_no(d):
    import pandas_market_calendars as mcal
    return len(mcal.get_calendar("NYSE").valid_days(DAY1, d))


def short_day(d):
    x = dt.date.fromisoformat(d)
    return f"{x.strftime('%a')} {x.month}/{x.day}"


def fmt_day(d):
    return dt.date.fromisoformat(d).strftime("%a %b %-d")

NOTES = {}  # pid -> one-off note shown under the greeting (from notes.json next to the output)


def build(rows, person, day, state=None):
    pid, name, group = person["participant_id"], person["first_name"], person["group"]
    new = person["stratum"] == "outside"
    rec = group == "recommendation"
    H, T = [], []  # html parts, text parts
    def p(h, t=None):
        H.append(h); T.append(t if t is not None else html.unescape(
            h.replace("<b>", "").replace("</b>", "").replace("<p>", "").replace("</p>", "")
             .replace("<br>", "\n")))
    p(f"<p>Hi {name},</p>")
    if NOTES.get(pid):
        p(f"<p>{NOTES[pid]}</p>")
    if new and day == DAY1:
        p("<p>Thanks for joining our 10-718 field pilot! Over the next one to two weeks you trade a "
          "virtual account. Shorting is allowed. "
          "Each trading evening you get an email like this one; reply before the next open with the "
          "positions you want. Orders fill at the 9:30 AM ET opening price, and positions are held "
          "until you change them.</p>")
    p("<p><b>Every participant has the same virtual account of $20,000</b> (no real money). "
      "The total value of your positions, longs plus shorts, can be at most your account value (it starts at $20,000 and moves with your P&amp;L); cash you don't use stays in the account.</p>")
    if day == DAY1:
        p(f"<p>{fmt_day(day)} is day 1: every account starts in cash, with no positions. "
          "Thursday is Thanksgiving (market closed) and Friday is a half day: the market closes at 1:00 PM ET.</p>")

    # ---- part 1: recommendations
    p(f"<p><b>1. Recommendations for {fmt_day(day)}</b></p>", f"1. RECOMMENDATIONS FOR {fmt_day(day).upper()}")
    if rec:
        p(("<p>Our model's portfolio for the 9:30 AM ET open on {}, for a $20,000 account. It is a target "
          "portfolio: a stock you hold that is not on the list means the model would go flat in it. "
          "You decide stock by stock whether to follow.</p>").format(fmt_day(day)))
        th = "".join(f"<th>{c}</th>" for c in
                     ["#", "Stock", "Action", "Shares", "$ amount", "Ref. price (prev close)", "Predicted 1-day return"])
        trs = []
        tl = ["#  Stock  Action  Shares  $amount  RefPrice  Pred.1d"]
        for i, r in enumerate(rows, 1):
            cells = [i, r["symbol"], r["side"], abs(int(r["shares"])), f"${abs(float(r['dollars'])):,.0f}",
                     f"${float(r['ref_price_prev_close']):,.2f}", f"{float(r['pred_return_bp']):+.0f} bp"]
            trs.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
            tl.append("  ".join(str(c) for c in cells))
        H.append(f"<table border='1' cellpadding='4' style='border-collapse:collapse'><tr>{th}</tr>{''.join(trs)}</table>")
        T.append("\n".join(tl))
    else:
        p("<p>None: you are in the <b>control group</b>, so you do not get recommendations. "
          "Pick your own trades, any US-listed stock or ETF.</p>")
        if person["stratum"] == "team":
            p("<p>Since you know how our model works, please make your own picks and don't try to "
              "reproduce its recommendations.</p>")

    # ---- part 2: account
    TD = "<td>{}</td>"
    money = lambda x: ("-" if x < 0 else "") + f"${abs(x):,.2f}"
    signed = lambda x: ("+" if x >= 0 else "-") + f"${abs(x):,.2f}"
    a = (state or {}).get(pid)
    if a is None:
        p("<p><b>2. Your account</b></p>", "2. YOUR ACCOUNT")
        p("<p>Cash $20,000.00, no positions. P&amp;L so far: $0.00.<br>"
          "<b>You can buy or short up to about $20,000</b> in total.</p>")
    else:
        sd = fmt_day(state["date"])
        p(f"<p><b>2. Your account (at the {sd} close)</b></p>", f"2. YOUR ACCOUNT (AT THE {sd.upper()} CLOSE)")
        p(f"<p><b>P&amp;L on {sd}: {signed(a['pnl_today'])}</b> &nbsp; (total since the start: {signed(a['pnl_total'])}; "
          f"costs on {sd}: {money(a['costs_today'])})<br>"
          f"Account value {money(a['equity'])} = cash {money(a['cash'])} + positions.</p>")
        if a["positions"]:
            th = "".join(f"<th>{c}</th>" for c in
                         ["Stock", "Shares (short < 0)", "Close", "Value"])
            trs, tl = [], ["Stock  Shares  Close  Value"]
            for sym, v in a["positions"].items():
                cells = [sym, v["shares"], f"${v['close']:,.2f}", money(v["value"])]
                trs.append("<tr>" + "".join(TD.format(c) for c in cells) + "</tr>")
                tl.append("  ".join(str(c) for c in cells))
            H.append(f"<table border='1' cellpadding='4' style='border-collapse:collapse'><tr>{th}</tr>{''.join(trs)}</table>")
            T.append("\n".join(tl))
        else:
            p("<p>No positions (all cash).</p>")
        p(f"<p><b>You can add about {money(a['room'])} of new buys or shorts</b> "
          f"(account value {money(a['equity'])} minus {money(a['gross'])} already in positions). "
          "Closing or cutting a position frees its value for new trades.</p>")
        if rec:
            p("<p>The recommended share counts above are for a fresh $20,000 account; scale them if you prefer.</p>")

    # ---- part 3: reply form
    p(f"<p><b>3. Your reply (before 9:25 AM ET on {fmt_day(day)})</b></p>", f"3. YOUR REPLY (BEFORE 9:25 AM ET ON {fmt_day(day).upper()})")
    p("<p>Reply to this email, copy the form below into your reply and fill in the blanks. "
      "Replies after 9:30 AM ET do not count. Stocks you don't mention keep yesterday's position.</p>")
    form = [f"Participant: {pid}", f"Trade date: {day}", ""]
    ex = [f"Participant: {pid}", f"Trade date: {day}", ""]
    if rec:
        form.append("Recommended stocks (decision = follow / skip / modify; target = BUY n, SHORT n or FLAT):")
        ex.append("Recommended stocks (decision = follow / skip / modify; target = BUY n, SHORT n or FLAT):")
        for i, r in enumerate(rows, 1):
            form.append(f"{i}. {r['symbol']} (recommended {r['side']} {abs(int(r['shares']))}) | decision: ____ | target: ____ | confidence 1-5: __")
        exs = [("AAA", "BUY", 20, "follow", "BUY 20", 4), ("BBB", "SHORT", 15, "skip", "FLAT", 2),
               ("CCC", "BUY", 30, "modify", "BUY 10", 3)]
        for i, (s, sd, n, d, t, c) in enumerate(exs, 1):
            ex.append(f"{i}. {s} (recommended {sd} {n}) | decision: {d} | target: {t} | confidence 1-5: {c}")
        ex.append("...")
        form += ["", "Other stocks you want to change (one per line: STOCK, BUY n / SHORT n / FLAT, confidence 1-5), or \"none\":", "____"]
        ex += ["", "Other stocks you want to change (one per line: STOCK, BUY n / SHORT n / FLAT, confidence 1-5), or \"none\":", "VOO BUY 5, confidence 3"]
        form += ["", "Why did you skip or change any recommendation? (one sentence):", "____"]
        ex += ["", "Why did you skip or change any recommendation? (one sentence):", "I don't like shorting, and I halved CCC because it already ran up a lot."]
    else:
        form += ["Positions to hold after the open (one per line: STOCK, BUY n / SHORT n / FLAT, confidence 1-5), or \"no change\":", "____"]
        ex += ["Positions to hold after the open (one per line: STOCK, BUY n / SHORT n / FLAT, confidence 1-5), or \"no change\":",
               "NVDA, BUY 20, confidence 4", "TSLA, SHORT 5, confidence 2", "AAPL, FLAT, confidence 3"]
        form += ["", "Why did you choose these trades? (one sentence):", "____"]
        ex += ["", "Why did you choose these trades? (one sentence):", "NVDA had strong earnings; I think TSLA is overpriced; taking profit on AAPL."]
    pre = "<pre>{}</pre>"
    p("<p><b>Form</b> (copy this):</p>", "FORM (copy this):")
    H.append(pre.format(html.escape("\n".join(form)))); T.append("\n".join(form))
    p("<p><b>Example</b> of a filled-in reply (format only, not advice):</p>", "EXAMPLE of a filled-in reply (format only, not advice):")
    H.append(pre.format(html.escape("\n".join(ex)))); T.append("\n".join(ex))
    p("<p>Thanks,<br>Lex</p>" if person.get("self") != "1" else f"<p>(Sent to yourself as participant {pid}.)</p>")
    subj = f"ML4Trading pilot Day {day_no(day)} ({short_day(day)}): your trades (reply by 9:25 AM ET)"
    return "\n".join(H), "\n\n".join(T), subj

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("recs", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--state", type=Path, default=None, help="state/<previous session>.json from ledger.py")
    ap.add_argument("--notes", type=Path, default=None, help="JSON {participant_id: one-off note}")
    ap.add_argument("--roster", type=Path, default=ROOT / "results/field_eval/pilot/roster.csv")
    args = ap.parse_args()
    rows = list(csv.DictReader(open(args.recs)))
    state = json.load(open(args.state)) if args.state else None
    if args.notes:
        NOTES.update(json.load(open(args.notes)))
    people = list(csv.DictReader(open(args.roster)))
    day = rows[0]["date"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for person in people:
        pid = person["participant_id"]
        h, t, s = build(rows, person, day, state)
        (args.out_dir / f"{pid}.html").write_text(h)
        (args.out_dir / f"{pid}.txt").write_text(t)
        (args.out_dir / f"{pid}.subject").write_text(s)
        (args.out_dir / f"{pid}.to").write_text(person["email"])
    print("built", len(people), "emails for", day, "with", len(rows), "recommended stocks")


if __name__ == "__main__":
    main()
