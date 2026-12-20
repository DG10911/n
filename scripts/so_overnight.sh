#!/usr/bin/env bash
# Full runs with team history (+3 seeds for the main LightGBM), then blend with blend1's runs -> out/blend2.
cd "$(dirname "$0")/.."
run(){ n=$1; shift; echo "== $n ($*)  $(date +%H:%M)"; .venv/bin/python src/so_train.py --name "$n" "$@" > "out/$n.log" 2>&1
       echo "exit=$?"; grep -E "VALID|done in" "out/$n.log" | cut -c1-160; }
T=(--resid-hist --hist-add team team_btype)
run lgb_r15t "${T[@]}" --params '{"num_leaves":15}' --seeds 3
run lgb_r31t "${T[@]}" --params '{"num_leaves":31}'
run cat_rt --model cat "${T[@]}"
.venv/bin/python src/so_blend.py out/lgb_r15 out/lgb_r31 out/cat_r out/lgb_r15t out/lgb_r31t out/cat_rt --name blend2 2>&1 \
  | grep -E "weights|BLEND|wrote" | cut -c1-220
.venv/bin/python src/check_submission.py out/blend2/submission.csv --data data/real 2>&1 | tail -1
echo "finished $(date +%H:%M)"
