# ML Super Over: release-day battle plan

Predict each death-over delivery (overs 16–20): dot / single / double / four / six / wicket / extra.
Scored on **macro-F1**. Round: **21 Dec, 10:00 AM → 10:00 PM IST**. **5 uploads in total** (the daily limit
only resets at midnight, after the round closes). Final rank = private score of your **best public upload**.

## Setup (already done on this laptop)

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

## The day, hour by hour

| Time (IST) | Do | Upload |
|---|---|---|
| 10:00 | Download everything into `data/real/`. Read the problem statement and starter notebook. | |
| 10:05 | `.venv/bin/python src/eda.py --data data/real \| tee out/eda.txt` (see "Reading the EDA" below) | |
| 10:15 | `.venv/bin/python src/train.py --data data/real --model lgb --name lgb1` (~3 min) | |
| 10:30 | Check the public score of lgb1 against its `OOF ... tuned=` line | **#1** `out/lgb1/submission.csv` |
| 10:30–12:30 | Feature work (below), one change at a time, LightGBM only, keep what raises OOF | |
| 11:00 | In a second terminal: `src/tune.py --model lgb --minutes 40` (don't run during other heavy jobs) | |
| 12:30 | `./run_all.sh data/real r1` (LightGBM + XGBoost + CatBoost + blend, ~15 min) | **#2** `out/r1_blend/submission.csv` |
| 13:00–17:00 | More features, tune xgb/cat (`--model xgb --minutes 30`), try `--balanced` | |
| 17:00 | `./run_all.sh data/real r2` with the best settings | **#3** if OOF clearly beats #2 |
| 18:30 | `./run_all.sh data/real final --seeds 3` (~45 min) | **#4** |
| 21:00 | Spare upload, for a fix or a clearly better blend only | #5 |
| **21:30** | Push repo to GitHub, submit the link in the Submission tab | |

**Upload rule:** because your *best public* upload is the one that counts, only upload files you'd be happy to
be judged on. Never upload a long shot that might get lucky on the public part and then lose on the private part.
Trust OOF (on ~100k+ rows) over the public leaderboard (a fraction of the test set).

## Reading the EDA

- **Columns not resolved** → add their names to `ALIASES` in `src/features.py`. The sequence features
  (runs this over, batter balls faced and runs so far, bowler economy so far) need match, over, ball and
  score; batter/bowler columns add more.
- **"% of test matches seen in train"** near 0% → grouped CV by match is used automatically (correct).
  Near 100% → plain stratified CV is used.
- **Adversarial AUC > 0.6** → train and test differ. Drop the top separating columns with `--drop` if
  they're IDs or time-like, and re-check OOF.
- **Next-row score deltas look like {0,1,2,4,6}** → consecutive balls are in test; see `--lookahead`.

## Feature ideas to try (in this order)

1. Whatever the problem statement mentions as important (pitch, field, pressure) but isn't resolved yet.
2. Batter and bowler career stats across all of train: strike rate, boundary %, dot %, wicket %, extras %
   (the target encoding already gives per-class rates; add the numeric columns that exist per player).
3. Matchup stats: `pair_bat_bowl` is already target-encoded; also try batter×venue, bowler×pitch.
4. Pressure interactions: required rate × wickets in hand, balls left × runs needed.
5. Drop noisy features: check the importance list in each log, drop near-zero ones with `--drop`.

## Commands

```bash
src/eda.py      --data data/real                                  # understand the data
src/train.py    --data data/real --model lgb|xgb|cat --name X     # one model, 5-fold CV
                [--seeds 3] [--balanced] [--params out/params_lgb.json --lr 0.03]
                [--drop col ...] [--group match_id|none] [--target col] [--lookahead]
src/tune.py     --data data/real --model lgb --minutes 40         # Optuna -> out/params_lgb.json
src/blend.py    out/A out/B out/C --data data/real --name blendX  # blend + re-tune class weights
./run_all.sh    data/real TAG [train args]                        # all 3 models + blend
```

Every run writes `out/<name>/` with `submission.csv`, `oof.npy`, `test_proba.npy` and `run.json`
(settings, OOF scores, class weights) so the best upload can be reproduced exactly.

## How it works

- **Features** (`src/features.py`): balls left, required/current run rate and the gap between them,
  wickets in hand, previous-ball and last-6-ball runs/wickets, runs so far this over, batter balls faced
  and runs so far, bowler balls and economy so far. All use only balls before the current one.
- **Players**: batter, bowler and batter×bowler pair are target-encoded out-of-fold (smoothed per-class rates)
  plus frequency counts. Raw player IDs made CatBoost overfit badly, so they're off by default (`--native-highcard`).
- **Models**: LightGBM, XGBoost, CatBoost with the same folds and features; grouped by match when test
  matches are unseen.
- **Macro-F1 decision rule**: predicted probabilities × per-class weights, weights tuned on OOF by
  coordinate ascent. This is the biggest single gain (+6 F1 points on simulated data), because it makes
  the model predict rare classes (extra, double, wicket) at the right rate.
- **Blend**: weights fit on OOF log loss, then class weights re-tuned on the blend.

## Simulated-data results (`src/make_fake_data.py`, scored against known answers with `src/score.py`)

| Version | OOF macro-F1 | Held-out macro-F1 |
|---|---|---|
| Original pipeline (basic features) | 0.217 | 0.217 |
| + sequence and matchup features, LightGBM | 0.272 | 0.274 |
| XGBoost | 0.269 | 0.273 |
| CatBoost | 0.272 | 0.278 |
| Blend (LightGBM + CatBoost) | **0.275** | 0.276 |

Held-out differences under ~0.005 are noise. The simulator contains the effects the features target
(set batters, matchups), so the feature gain will be smaller on real data. The point is that OOF tracks
held-out closely. Rerun with `python src/make_fake_data.py && ./run_all.sh data/fake sim`.

## `--lookahead`: check before using

If the test file holds consecutive balls of the same innings with a running score, the next row's score
and wickets give away the current ball's result (on fake data: 0.21 → 0.84 macro-F1). Off by default.
Use it only if the EDA shows consecutive balls *and* the rules allow it: they ban outside data and
hand-labelling but don't mention this. If unsure, ask contact@hack4hack.com before relying on it.
