#!/bin/bash
# Field pilot, every evening after the close: extend the data to today's close, value every account
# at today's close (ledger.py), then build the next session's recommendations (recommend.py).
# Alpaca keys come from ALPACA_ENV_FILE (a .env file) or from ALPACA_API_KEY / ALPACA_SECRET_KEY.
# Writes results/field_eval/logs/daily_<date>.done or .fail; a ledger failure leaves ledger_<date>.fail
# and does not stop the recommendations. After the extension, session_check.py appends the data's
# last session, its bar count, an early-close WARNING if any and the dividend counts to the extend
# log and to summary_<date>.txt, which also gets each step's outcome; the check never stops the run.
cd "$(dirname "$0")/../.." || exit 1
D=$(TZ=America/New_York date +%F)
LOG=results/field_eval/logs
SUM=$LOG/summary_$D.txt
mkdir -p $LOG
rm -f $LOG/daily_$D.done $LOG/daily_$D.fail $LOG/ledger_$D.fail
echo "nightly run $D, started $(TZ=America/New_York date '+%T %Z')" > $SUM
LEDGER="not run"
ENV=()
[ -n "$ALPACA_ENV_FILE" ] && ENV=(--env-file "$ALPACA_ENV_FILE")
export ML4T_WORKERS=4
if taskpolicy -c utility .venv/bin/python scripts/field_eval/extend_data.py --src data --dst data_live \
     "${ENV[@]}" > $LOG/extend_$D.log 2>&1 &&
   { .venv/bin/python scripts/field_eval/session_check.py --data-dir data_live --summary $SUM \
       >> $LOG/extend_$D.log 2>&1 || echo "session check: FAILED (extend_$D.log)" >> $SUM; true; } &&
   { if .venv/bin/python scripts/field_eval/ledger.py --date $D "${ENV[@]}" > $LOG/ledger_$D.log 2>&1
     then LEDGER=done; else touch $LOG/ledger_$D.fail; LEDGER="FAILED (ledger_$D.log)"; fi; true; } &&
   taskpolicy -c utility .venv/bin/python scripts/field_eval/recommend.py --data-dir data_live \
     > $LOG/recommend_after_$D.log 2>&1; then
  touch $LOG/daily_$D.done
else
  touch $LOG/daily_$D.fail
fi
{
  echo "ledger: $LEDGER"
  if [ -e $LOG/daily_$D.done ]; then
    echo "recommendation: done ($(grep -m1 '^data ends' $LOG/recommend_after_$D.log))"
  else
    echo "run: FAILED (daily_$D.fail; see extend_$D.log and recommend_after_$D.log)"
  fi
  echo "finished $(TZ=America/New_York date '+%T %Z')"
} >> $SUM
