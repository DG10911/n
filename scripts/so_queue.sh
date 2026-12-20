#!/usr/bin/env bash
# Sequential validation-only experiments. Usage: scripts/so_queue.sh "name|args" "name|args" ...
cd "$(dirname "$0")/.."
for spec in "$@"; do
  n=${spec%%|*}; args=${spec#*|}
  echo "== $n ($args)"
  # shellcheck disable=SC2086
  .venv/bin/python src/so_train.py --name "$n" --no-final $args 2>&1 | grep -E "VALID|per-class|rror|Traceback" | cut -c12-220
done
