#!/usr/bin/env bash
# Leak-free form reruns (validation only). Starts after F_form, F_form_lr, F_dyn have exited (+10 min for the blend).
cd "$(dirname "$0")/.."
for p in 27914 37045 37046; do while kill -0 $p 2>/dev/null; do sleep 20; done; done
sleep 600
B='--resid-hist --hist-add team team_btype --params {"num_leaves":15} --no-final'
run() { n=$1; shift; echo "== $n $*  $(date +%H:%M)"; "$@" > "out/$n.log" 2>&1; echo "exit=$?"; grep -E "VALID|done in|rror" "out/$n.log" | cut -c12-200; }
run xf_25    env FORM_WEIGHT=m3  .venv/bin/python src/exp/train_form_xf.py --name xf_25 $B --nested-resid
run xf_24    env FORM_WEIGHT=m3  .venv/bin/python src/exp/train_form_xf.py --name xf_24 $B --max-season 2024 --valid-season 2024
run xfall_25 env FORM_WEIGHT=all .venv/bin/python src/exp/train_form_xf.py --name xfall_25 $B --nested-resid
run xfall_24 env FORM_WEIGHT=all .venv/bin/python src/exp/train_form_xf.py --name xfall_24 $B --max-season 2024 --valid-season 2024
