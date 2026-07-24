#!/usr/bin/env bash
# run_for_hours.sh — continuous propose-only autonomy for a wall-clock window.
#
# Usage:
#   ./scripts/autonomy/run_for_hours.sh          # default 2 hours
#   DURATION_SEC=7200 CYCLE_SLEEP_SEC=300 ./scripts/autonomy/run_for_hours.sh

set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"

if [[ -f "$ROOT/venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/venv/bin/activate"
fi

DURATION_SEC="${DURATION_SEC:-7200}"
CYCLE_SLEEP_SEC="${CYCLE_SLEEP_SEC:-0}"
export AUTONOMY_NO_PR="${AUTONOMY_NO_PR:-1}"

mkdir -p output/autonomy/logs
END=$(( $(date +%s) + DURATION_SEC ))
i=0

echo "[autonomy] wall-clock run until $(date -r "$END" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || date -d "@$END") (~${DURATION_SEC}s)"
echo "[autonomy] sleep between cycles=${CYCLE_SLEEP_SEC}s; AUTONOMY_NO_PR=$AUTONOMY_NO_PR"
echo "[autonomy] propose-only: never merges, never deploys model artifacts"

while (( $(date +%s) < END )); do
  i=$((i + 1))
  echo
  echo "======== CYCLE $i @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ========"
  python scripts/autonomy/run_cycle.py --no-pr \
    | tee "output/autonomy/logs/stdout_cycle_$(printf '%04d' "$i").log" \
    || echo "[autonomy] cycle $i exited non-zero; continuing"

  if (( CYCLE_SLEEP_SEC > 0 )); then
    if (( $(date +%s) + CYCLE_SLEEP_SEC >= END )); then
      echo "[autonomy] remaining time < sleep; stopping"
      break
    fi
    echo "[autonomy] sleeping ${CYCLE_SLEEP_SEC}s ..."
    sleep "$CYCLE_SLEEP_SEC"
  fi
done

echo "[autonomy] done after $i cycles. Review docs/autonomy/proposals/"
