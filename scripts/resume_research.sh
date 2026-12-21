#!/usr/bin/env bash
# Resume the persistent experiment runner (no-op if one is already running). Keeps the Mac awake while it runs.
# Arg 1: deadline HH:MM after which no job may END (default 21:30; a job is skipped if start + timeout passes it).
cd "$(dirname "$0")/.."
pgrep -f "scripts/autonomous_research.py" >/dev/null && { echo "runner already running"; exit 0; }
nohup caffeinate -i .venv/bin/python scripts/autonomous_research.py --stop-at "${1:-21:30}" >> .context/research_state/runner.log 2>&1 &
echo "runner started (pid $!)"
