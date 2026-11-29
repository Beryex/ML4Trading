# Field evaluation: pilot and order-rule variants

Scripts for the Field Evaluation Design and Model Revision assignment. Run them from the
repository root. Runs go to `runs/`, tables and recommendations to `results/field_eval/`, and the
extended dataset to `data_live/` and `data_pred/`; all of these are git-ignored.

## Pilot (`PILOT_PROTOCOL.md`)

```bash
# once: split the participants into the recommendation and control groups
python scripts/field_eval/assign_groups.py participants.csv --seed 20261118 > assignment.csv

# every evening after the close (Alpaca keys: ALPACA_ENV_FILE=path/to/.env, or ALPACA_API_KEY and
# ALPACA_SECRET_KEY in the environment)
scripts/field_eval/run_daily.sh
#   extend_data.py -> data_live/          bars up to today's close
#   ledger.py      -> results/field_eval/pilot/state/<today>.json   every account at today's close
#   recommend.py   -> results/field_eval/recs/<next session>.csv    the next session's portfolio

# then build the emails (recommendations, account, reply form) for every participant
python scripts/field_eval/build_mail.py results/field_eval/recs/<next>.csv \
    results/field_eval/pilot/sent/<next> --state results/field_eval/pilot/state/<today>.json
```

`extend_data.py` appends Alpaca SIP 30-minute regular-session bars after the dataset's last
session. On the overlap week it compares closes with the dataset, rescales the source for splits
made after the dataset ends, and rescales Alpaca's volume to the dataset's volume definition
(Alpaca reports about 1.47 times more). Over-the-counter listings have no Alpaca data and simply
end. `recommend.py` refits the frozen v29 configuration for the month of the next session, exactly
as the walk-forward does, and turns that session's predictions into whole-share positions with
the backtest's order rule. `ML4T_WORKERS` (default 4) caps the feature build's processes.

`ledger.py` keeps one paper account per participant. Each session it applies that day's
decisions (`results/field_eval/pilot/decisions/<date>.csv`: participant_id, symbol, signed
target_shares, where 0 is flat; only the stocks a participant changes) at the official open,
charges the backtest's costs (half of a 4 bp spread on exits, $0.0035 a share with a $0.35
minimum per order, 1 % a year borrow on shorts) and values the account at the official close
(Alpaca SIP daily bars). It also keeps two benchmarks: ENGINE, which follows every recommendation
exactly, and VOO bought with $20,000 on day 1 and held. Check: a participant who follows every
recommendation has the same account as ENGINE to the cent.

`build_mail.py` writes one email per participant: the recommendations (control group: none), the
account at the last close (P&L that day and in total, positions, and how much more they can buy
or short, which is the account value minus the gross value of the positions) and a reply form
with a filled-in example. Participants reply by email; their answers are copied into the
decisions file. Names and email addresses live only in the git-ignored
`results/field_eval/pilot/roster.csv` (participant_id, first_name, group, stratum, email, self).

`decision_log_template.csv` lists the fields each decision records.

## Order-rule variants (the TA's questions on the Initial ML Solution)

```bash
python scripts/field_eval/order_rule_variants.py            # test path, both frozen models
python scripts/field_eval/order_rule_variants_val.py v29    # validation, fold-mean net Sharpe
python scripts/field_eval/order_rule_variants_val.py P3b
```

The variants re-trade the saved predictions of `runs/report/v29` and `runs/report/p3b` with one
order-rule setting changed: long only, short only, a cost check of 2 or 3 times the round-trip
cost, and long only with 2 times. The unchanged rows reproduce the recorded test metrics and
validation Sharpes exactly.
