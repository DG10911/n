#!/usr/bin/env bash
# Release-day full pipeline: data report -> 3 models -> blend.
# Usage: ./run_all.sh [data_dir] [tag] [extra train.py args...]
#   ./run_all.sh data/real r1
#   ./run_all.sh data/real r2 --seeds 3          # final, steadier version
# Models run one after another (8 GB RAM). Logs go to out/<tag>_*.log.
set -euo pipefail
cd "$(dirname "$0")"
DATA=${1:-data/real}; TAG=${2:-r1}; shift 2 || true
PY=.venv/bin/python
mkdir -p out

EDA="out/eda_$(basename "$DATA").txt"
[ -f "$EDA" ] || $PY src/eda.py --data "$DATA" | tee "$EDA"

for M in lgb xgb cat; do
  echo "=== $M"
  P=(); [ -f "out/params_$M.json" ] && P=(--params "out/params_$M.json" --lr 0.03)
  $PY src/train.py --data "$DATA" --model "$M" --name "${TAG}_$M" ${P[@]+"${P[@]}"} "$@" 2>&1 \
    | tee "out/${TAG}_$M.log" | grep -E "fold|OOF|done"
done

echo "=== blend"
$PY src/blend.py "out/${TAG}_lgb" "out/${TAG}_xgb" "out/${TAG}_cat" --data "$DATA" --name "${TAG}_blend" 2>&1 \
  | tee "out/${TAG}_blend.log" | grep -E "logloss|weights|wrote"
echo "Upload: out/${TAG}_blend/submission.csv"
