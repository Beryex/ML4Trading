#!/bin/bash
# Field pilot, every evening after the close: extend the data to today's close, value every account
# at today's close (ledger.py), then build the next session's recommendations (recommend.py).
# Alpaca keys come from ALPACA_ENV_FILE (a .env file) or from ALPACA_API_KEY / ALPACA_SECRET_KEY.
# Writes results/field_eval/logs/daily_<date>.done or .fail; a ledger failure leaves ledger_<date>.fail
# and does not stop the recommendations.
cd "$(dirname "$0")/../.." || exit 1
D=$(TZ=America/New_York date +%F)
LOG=results/field_eval/logs
mkdir -p $LOG
rm -f $LOG/daily_$D.done $LOG/daily_$D.fail $LOG/ledger_$D.fail
ENV=()
[ -n "$ALPACA_ENV_FILE" ] && ENV=(--env-file "$ALPACA_ENV_FILE")
export ML4T_WORKERS=4
if taskpolicy -c utility .venv/bin/python scripts/field_eval/extend_data.py --src data --dst data_live \
     "${ENV[@]}" > $LOG/extend_$D.log 2>&1 &&
   { .venv/bin/python scripts/field_eval/ledger.py --date $D "${ENV[@]}" > $LOG/ledger_$D.log 2>&1 \
       || touch $LOG/ledger_$D.fail; true; } &&
   taskpolicy -c utility .venv/bin/python scripts/field_eval/recommend.py --data-dir data_live \
     > $LOG/recommend_after_$D.log 2>&1; then
  touch $LOG/daily_$D.done
else
  touch $LOG/daily_$D.fail
fi
