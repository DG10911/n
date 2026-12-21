#!/usr/bin/env bash
# Resume the persistent experiment runner (no-op if one is already running). Keeps the Mac awake while it runs.
cd "$(dirname "$0")/.."
pgrep -f "scripts/autonomous_research.py" >/dev/null && { echo "runner already running"; exit 0; }
nohup caffeinate -i .venv/bin/python scripts/autonomous_research.py --stop-at "${1:-19:00}" >> .context/research_state/runner.log 2>&1 &
echo "runner started (pid $!)"
