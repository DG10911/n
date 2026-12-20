# ML Super Over: pipeline ready for release day

Predict each death-over delivery (overs 16–20) as dot / single / double / four / six / wicket / extra.
Scored on **macro-F1**. Round: **21 Dec, 10:00 AM → 10:00 PM IST**, up to 5 uploads per day.

## Setup (done once)

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

## Release-day checklist

1. **10:00**: download train, test, sample submission and the starter notebook into `data/real/`.
2. Read the problem statement for: the target column name, whether rows have a match id and ball order, and anything said about how test rows were sampled.
3. Baseline run (≈2–3 min on 120k rows):
   ```bash
   .venv/bin/python src/train.py --data data/real --name base
   ```
   Check the log lines `id=… target=…`, `resolved columns:` and `group …`. If a cricket column wasn't
   recognised, add its name to `ALIASES` in `src/features.py`. If the target can't be guessed, pass `--target`.
4. **Upload #1**: `out/base/submission.csv`. Compare its public score with the `OOF macro-F1 tuned` line.
   If they're close, trust CV and use uploads only to confirm big gains.
5. Iterate (one change at a time, keep what improves OOF):
   - `--seeds 3` for a steadier final model (3× slower)
   - `--balanced` (class-weighted training; sometimes beats post-hoc weights alone)
   - `--native-highcard` (also give players to LightGBM as raw categoricals)
   - `--lr 0.03 --leaves 31` if folds stop very early
   - `--drop col1 col2` for columns that look like IDs or leaks
6. Before 10:00 PM: push this repo to GitHub and submit the link in the Submission tab
   (prize winners must reproduce their best upload from it).

## How it works

- `src/features.py`: derives balls left, required/current run rate and the gap between them, wickets in hand,
  and context from earlier balls (runs/wickets on the previous ball and the last 6). Each feature is
  built only if its input columns exist.
- `src/train.py`: stratified K-fold LightGBM (grouped by match when test matches don't appear in train),
  out-of-fold target encoding plus frequency encoding for player columns, then **per-class probability
  weights tuned on out-of-fold predictions to maximise macro-F1**. Each run writes `out/<name>/` with
  `submission.csv`, `oof.npy`, `test_proba.npy` (for blending) and `run.json`.
- `src/make_fake_data.py` + `src/score.py`: a simulated dataset with known test answers, used to test the pipeline.

## Results on simulated data

| Run | OOF macro-F1 | Held-out macro-F1 |
|---|---|---|
| argmax, players as native categoricals | 0.173 | — |
| + tuned class weights | 0.215 | 0.206 |
| players target-encoded only (default) | 0.209 | **0.209** |

The simulator is noisy on purpose. The real scores will differ; what matters is that OOF tracks held-out closely.

## `--lookahead`: check before using

If the test file holds consecutive balls of the same innings with a running score, the *next* row's
score and wickets give away the current ball's result. `--lookahead` adds those deltas (on fake data:
0.21 → 0.84). It is off by default. Only use it if the data actually has this structure and the rules
allow it: they ban outside data and hand-labelling, and don't mention this case. If unsure, ask
contact@hack4hack.com. Organizers often remove this by shuffling test rows or sampling one ball per sequence.
