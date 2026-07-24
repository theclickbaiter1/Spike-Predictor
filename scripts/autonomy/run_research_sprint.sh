#!/usr/bin/env bash
# Unattended 30-minute research sprint (no sleeps between tests).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT="$(pwd)"
if [[ -f "$ROOT/venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/venv/bin/activate"
fi
mkdir -p output/autonomy/research_sprint
MINUTES="${MINUTES:-30}"
echo "[sprint-runner] launching ${MINUTES}m research sprint @ $(date -u +%Y-%m-%dT%H:%M:%SZ)"
exec python scripts/autonomy/research_sprint.py --minutes "$MINUTES"
