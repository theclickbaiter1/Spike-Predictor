#!/usr/bin/env bash
# run_3day.sh — continuous propose-only autonomy loop for ~3 days.
#
# Usage (from repo root, with venv):
#   chmod +x scripts/autonomy/run_3day.sh
#   ./scripts/autonomy/run_3day.sh
#
# Env:
#   CYCLE_SLEEP_SEC   seconds between cycles (default 7200 = 2h)
#   MAX_CYCLES        hard stop (default 36 ≈ 3 days at 2h)
#   AUTONOMY_NO_PR=1  proposals only, no draft PRs

set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"

if [[ -f "$ROOT/venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/venv/bin/activate"
fi

CYCLE_SLEEP_SEC="${CYCLE_SLEEP_SEC:-7200}"
MAX_CYCLES="${MAX_CYCLES:-36}"
NO_PR_FLAG=()
if [[ "${AUTONOMY_NO_PR:-0}" == "1" ]]; then
  NO_PR_FLAG+=(--no-pr)
fi

mkdir -p output/autonomy/logs
echo "[autonomy] starting 3-day loop max_cycles=$MAX_CYCLES sleep=${CYCLE_SLEEP_SEC}s"
echo "[autonomy] propose-only: never merges, never deploys model artifacts"

for ((i=1; i<=MAX_CYCLES; i++)); do
  echo
  echo "======== CYCLE $i / $MAX_CYCLES @ $(date -u +%Y-%m-%dT%H:%M:%SZ) ========"
  python scripts/autonomy/run_cycle.py "${NO_PR_FLAG[@]}" \
    | tee "output/autonomy/logs/stdout_cycle_$(printf '%04d' "$i").log" \
    || echo "[autonomy] cycle $i exited non-zero; continuing"

  if (( i < MAX_CYCLES )); then
    echo "[autonomy] sleeping ${CYCLE_SLEEP_SEC}s ..."
    sleep "$CYCLE_SLEEP_SEC"
  fi
done

echo "[autonomy] done. Review output/autonomy/proposals/ and open PRs."
