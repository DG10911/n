#!/usr/bin/env bash
# Release-day full pipeline: data report -> models -> blend -> submission check.
# Usage: [MODELS="lgb cat"] ./run_all.sh [data_dir] [tag] [extra train.py args...]
#   ./run_all.sh data/real r1 --rescale ball_speed=0.9
#   ./run_all.sh data/real final --seeds 3 --rescale ball_speed=0.9
#   MODELS="lgb xgb cat" ./run_all.sh data/real r2      # include XGBoost (got blend weight 0 in all 3 tests)
# Timing at 245k train rows: lgb ~4 min, cat ~13 min, xgb ~6 min, blend ~1 min; x3 with --seeds 3.
# Models run one after another (8 GB RAM). Logs go to out/<tag>_*.log.
set -euo pipefail
cd "$(dirname "$0")"
DATA=${1:-data/real}; TAG=${2:-r1}; shift 2 || true
PY=.venv/bin/python
mkdir -p out

EDA="out/eda_$(basename "$DATA").txt"
[ -f "$EDA" ] || $PY src/eda.py --data "$DATA" | tee "$EDA"

MODELS=${MODELS:-lgb cat}
for M in $MODELS; do
  echo "=== $M"
  P=(); [ -f "out/params_$M.json" ] && P=(--params "out/params_$M.json" --lr 0.03)
  $PY src/train.py --data "$DATA" --model "$M" --name "${TAG}_$M" ${P[@]+"${P[@]}"} "$@" 2>&1 \
    | tee "out/${TAG}_$M.log" | grep -E "fold|OOF|done"
done

echo "=== blend"
RUNS=(); for M in $MODELS; do RUNS+=("out/${TAG}_$M"); done
$PY src/blend.py "${RUNS[@]}" --data "$DATA" --name "${TAG}_blend" 2>&1 \
  | tee "out/${TAG}_blend.log" | grep -E "logloss|weights|wrote"
$PY src/check_submission.py "out/${TAG}_blend/submission.csv" --data "$DATA" | tail -3
echo "Candidate upload: out/${TAG}_blend/submission.csv  (after uploading: src/check_submission.py ... --log SCORE)"
