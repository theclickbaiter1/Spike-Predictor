#!/usr/bin/env bash
# Keep research_sprint alive for MINUTES wall-clock; auto-restart on crash.
set -uo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
# shellcheck disable=SC1091
[[ -f "$ROOT/venv/bin/activate" ]] && source "$ROOT/venv/bin/activate"
export PYTHONUNBUFFERED=1
MINUTES="${MINUTES:-30}"
END=$(( $(date +%s) + MINUTES * 60 ))
LOG="$ROOT/output/autonomy/research_sprint/sprint.nohup.log"
mkdir -p "$(dirname "$LOG")"
echo "[supervisor] wall clock until $(date -r "$END" '+%H:%M:%S' 2>/dev/null || echo "$END") (~${MINUTES}m)" | tee -a "$LOG"

while (( $(date +%s) < END )); do
  LEFT=$(( END - $(date +%s) ))
  # minutes as float for python
  LEFT_MIN=$(python -c "print(max(0.1, $LEFT/60.0))")
  echo "[supervisor] launch at $(date -u +%H:%M:%SZ) remaining=${LEFT}s" | tee -a "$LOG"
  python scripts/autonomy/research_sprint.py --minutes "$LEFT_MIN" --skip-papers \
    >>"$LOG" 2>&1 || echo "[supervisor] child exited $? — restarting" | tee -a "$LOG"
  # brief pause before restart
  if (( $(date +%s) + 5 >= END )); then
    break
  fi
  sleep 2
done
echo "[supervisor] finished at $(date -u +%H:%M:%SZ)" | tee -a "$LOG"
