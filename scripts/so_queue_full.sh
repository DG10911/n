#!/usr/bin/env bash
# Full runs (validation + final refit); keeps each run's full log in out/<name>.log. Usage: scripts/so_queue2.sh "name|args" ...
cd "$(dirname "$0")/.."
for spec in "$@"; do
  n=${spec%%|*}; args=${spec#*|}
  echo "== $n ($args)  $(date +%H:%M)"
  # shellcheck disable=SC2086
  .venv/bin/python src/so_train.py --name "$n" $args > "out/$n.log" 2>&1
  echo "exit=$?"; grep -E "VALID|per-class|done in|rror" "out/$n.log" | cut -c12-200
done
