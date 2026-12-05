#!/bin/bash
# Deploy the dividend-pull fix (extend_data.py) and the early-close check (session_check.py,
# run_daily.sh) from this checkout into the pilot's folder. Run by hand, after review, between two
# nightly runs (it refuses while one is running):
#
#     scripts/field_eval/deploy_fix.sh <the pilot's folder>
#
# 1. Backs up the pilot's data_live (an APFS clone, MANIFEST.json and live_extension.json with it)
#    to <pilot>/data_live_backup_<its pull's end date>/: run_daily.sh rebuilds data_live every
#    evening, so this is the only copy of the data the runs made on it were fitted on.
# 2. Backs up the code files it replaces to <pilot>/runs/code_backup_<now>/scripts/field_eval/.
# 3. Copies the changed files into <pilot>/scripts/field_eval/, checks them, and runs the
#    early-close check on the pilot's data_live (read only).
# 4. Prints how to revert.
# It refuses if a file it replaces is not the version it was written against (commit 96b56ec).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
[ $# -eq 1 ] || { echo "usage: $0 <the pilot's folder>" >&2; exit 2; }
PILOT="$1"
BASE=96b56ec
REPLACED=(extend_data.py run_daily.sh README.md)
ADDED=(session_check.py)
DST="$PILOT/scripts/field_eval"
# The deploying checkout's Python: the pilot's .venv links to its owner's Python install, which
# another account cannot run. Any Python with pandas and pandas_market_calendars works.
PY="${PY:-$REPO/.venv/bin/python}"

die() { echo "deploy_fix: $*" >&2; exit 1; }
[ -d "$DST" ] && [ -d "$PILOT/data_live" ] || die "$PILOT has no scripts/field_eval or data_live"
if pgrep -fl 'scripts/field_eval/(run_daily\.sh|extend_data\.py|ledger\.py|recommend\.py)'; then
  die "a nightly run is in progress; deploy after it ends"
fi
for f in "${REPLACED[@]}"; do
  git -C "$REPO" show "$BASE:scripts/field_eval/$f" | cmp -s - "$DST/$f" \
    || die "$DST/$f is not the $BASE version; compare it before deploying"
done
for f in "${ADDED[@]}"; do
  [ ! -e "$DST/$f" ] || die "$DST/$f already exists"
done

END=$("$PY" -c \
  'import json,sys; print(json.load(open(sys.argv[1]))["live_extension"]["end"])' \
  "$PILOT/data_live/MANIFEST.json")
DATA_BK="$PILOT/data_live_backup_$END"
CODE_BK="$PILOT/runs/code_backup_$(TZ=America/New_York date +%Y-%m-%d_%H%M)/scripts/field_eval"
[ ! -e "$DATA_BK" ] || die "$DATA_BK already exists"

# 1. the data
cp -cR "$PILOT/data_live" "$DATA_BK"
cmp -s "$PILOT/data_live/MANIFEST.json" "$DATA_BK/MANIFEST.json" || die "data backup differs"
echo "data_live (pull of $END) backed up to $DATA_BK"
# 2. the code it replaces
mkdir -p "$CODE_BK"
for f in "${REPLACED[@]}"; do cp -p "$DST/$f" "$CODE_BK/$f"; done
echo "replaced code backed up to $CODE_BK"
# 3. the new code
for f in "${REPLACED[@]}" "${ADDED[@]}"; do
  cp "$HERE/$f" "$DST/$f"
  cmp -s "$HERE/$f" "$DST/$f" || die "copy of $f differs"
done
chmod a+r "$DST/session_check.py"
bash -n "$DST/run_daily.sh"
for f in extend_data.py session_check.py; do
  "$PY" -c 'import ast,sys; ast.parse(open(sys.argv[1]).read())' "$DST/$f"
done
echo "deployed: ${REPLACED[*]} ${ADDED[*]} -> $DST"
echo "--- early-close check on the pilot's data_live (read only):"
"$PY" "$DST/session_check.py" --data-dir "$PILOT/data_live"

# 4. how to revert (also kept beside the code backup)
{
  echo "To revert the code (between two nightly runs):"
  for f in "${REPLACED[@]}"; do echo "  cp -p \"$CODE_BK/$f\" \"$DST/$f\""; done
  for f in "${ADDED[@]}"; do echo "  rm \"$DST/$f\""; done
  echo "The data needs no revert: run_daily.sh rebuilds data_live from data/ every evening."
  echo "$DATA_BK is the pull runs/live/v29_<the session after $END> was fitted on. To reproduce"
  echo "that run, run recommend.py --data-dir $DATA_BK from a separate checkout of $BASE,"
  echo "never in $PILOT: recommend.py writes data_pred/, runs/live/ and"
  echo "results/field_eval/recs/ under its own checkout."
} | tee "$CODE_BK/REVERT.txt"
