# ML Super Over: release-day battle plan

Predict each death-over delivery (overs 16–20): dot / single / double / four / six / wicket / extra.
Scored on **macro-F1**. Round: **21 Dec, 10:00 AM → 10:00 PM IST**.

**The rules that shape everything** (from the event page and Hack4Hack's four past ML events; details in
`.context/research/hack4hack.md`):
- **5 uploads in total.** The daily limit resets at midnight, after the round closes.
- **Your final rank = private score of your single best *public* upload.** You don't pick a final file.
- Scores appear at the next 15-minute refresh, so **make the last upload by 21:30**.
- Past events: 30% public / 70% private test split. Labels must be **exact lowercase**. Files must be ≤ 15 MB
  `.csv`. Rejected files don't cost an upload.
- **Every past Hack4Hack dataset had a deliberate train→test shift.** For example, test speeds were scaled ×0.82,
  and fixing that was a past team's biggest gain. Train labels were **noisy (2–13%)**, test labels clean.
  The **starter notebook and problem statement named the trap every time**, so read them first.
- Outside data (real IPL ball-by-ball etc.) is banned. Code link due in the Submission tab before 22:00.

## Setup (already done on this laptop)

```bash
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -r requirements.txt
```

## The day, hour by hour

| Time (IST) | Do | Upload |
|---|---|---|
| 10:00 | Download the zip into `data/real/`. **Read the problem statement and the starter notebook's "ideas / what makes it hard" section first.** | |
| 10:05 | `.venv/bin/python src/eda.py --data data/real \| tee out/eda.txt` (5 min). Read it with the guide below. | |
| 10:15 | If the EDA says the next row reveals the label, **email the organizers the question below now**. | |
| 10:20 | `.venv/bin/python src/train.py --data data/real --name lgb1 [--rescale ...]` (~3 min) | |
| 10:30 | `src/check_submission.py out/lgb1/submission.csv --data data/real` | **#1** lgb1 (format and score sanity check) |
| 10:45 | Note the public score: `src/check_submission.py ... --log 0.xxxx` | |
| 10:45–12:30 | Feature work, one change at a time, LightGBM only. `out/experiments.csv` shows what helped. | |
| 11:00 | Second terminal: `src/tune.py --data data/real --model lgb --minutes 40` | |
| 12:30 | `./run_all.sh data/real r1 [--rescale ...]` (LightGBM + CatBoost + blend + check; ~10 min at 120k rows, ~18 min at 250k) | **#2** `out/r1_blend` |
| 13:00–17:00 | More features. Tune cat/xgb. Optionally add `--model lr` to a blend; the blend sets its weight to 0 if it doesn't help. | |
| 17:00 | `./run_all.sh data/real r2 ...` with the best settings | **#3** only if OOF beats #2 by > 0.003 |
| 18:30 | `./run_all.sh data/real final --seeds 3 ...` (~30 min at 120k rows, ~55 min at 250k) | **#4** |
| 21:00 | Spare: a fix, or a clearly better blend only | #5 by **21:30** |
| **21:30** | Commit, push to GitHub, submit the link in the Submission tab. | |

**Upload discipline** (research: `.context/research/macro_f1_techniques.md`):
- The public split's noise is about **±0.003–0.004 (1 SD)**. Ignore public differences under ~0.007.
  Pick by OOF.
- Only upload files you'd accept as final: a lucky public score gets locked in as your final.
- Run `check_submission.py` before every upload and `--log` the score after. It keeps the time, file, score,
  git commit and SHA-256 that prize verification needs.

## Reading upload #1: public score vs your OOF score

| Gap (public − OOF tuned) | Likely meaning | Do |
|---|---|---|
| within ±0.007 | CV is trustworthy | Choose everything by OOF from now on |
| public **higher** by 0.01–0.05 | Expected in Hack4Hack datasets: train labels are noisy, test labels clean, so OOF underestimates | Fine. Keep choosing by OOF, and maybe try `--prune-noise 0.05` as one upload |
| public **lower** by > 0.01 | A train→test shift the model hasn't handled | Re-read the starter notebook and the EDA drift section. Look for a missed `--rescale`, a column to `--drop`, or a different group split |
| public very low (< argmax-level) | Wrong label mapping or id order | Re-run `check_submission.py` and check the label spelling against the problem statement |

## Reading the EDA (`src/eda.py`)

| Section | What it means → what to do |
|---|---|
| **resolved cricket columns** / `fuzzy-matched` lines | Check each mapping. Wrong or missing → edit `ALIASES` in `src/features.py`. |
| **numeric drift** + `!! 'col' is scaled by ~0.85 in test` | **The Hack4Hack shift.** Add `--rescale col=0.85` to every run. On simulated data this was worth +0.020 while CV didn't change at all: CV can't see it, only this report can. |
| **categorical share drift** | A different venue/pitch mix in test. Usually fine; if large, check the starter notebook's hint. |
| **adversarial AUC** (grouped by match) | > 0.6 after rescaling → shift remains. Drop ID-like or time-like top columns (`--drop`). `--adv-weight` helped ~0 on simulated data once drift was fixed, and it switches itself off if the shift is too strong. |
| **lookahead decode** | > baseline + 20 points → the next row reveals the label. Grey area: send the question below. |
| **previous-row … accuracy** high | `!!!` the score column is recorded *after* the ball, so it leaks the label. Ask; meanwhile shift score/wickets back one row. |
| **label share across id deciles** | Spread > 0.03 → ids carry label info (a past event had this). Use it for CV only unless approved. |
| **duplicates / conflicting labels** | Gives a rough label-noise floor. If noise looks high, try `--prune-noise 0.05` as the "CV can't see it" upload. It didn't help on randomly flipped labels in simulation. |
| **model family test** | Stumps ≈ deep trees → additive generator: add `--model lr` to the blend and spend time on the decision rule. Deep clearly best → stay with GBDT + features. |

**Question to email the organizers** (keep the reply, in case a prize is checked):
> The test file contains consecutive deliveries of the same innings with a running score and wickets. Are we
> allowed to use features computed from other test rows of the same innings, including later deliveries (e.g.
> the next row's score change), or should each test row be predicted only from its own features and earlier
> deliveries? Also, is the `score` column recorded before or after the delivery?

Until they answer yes in writing, the default pipeline uses only earlier balls. `--lookahead` exists but stays off.

## Feature ideas, in priority order (research: `.context/research/cricket_domain.md`)

Already built when the columns exist (all from earlier balls only):
- **Chase state:** balls left, RRR, CRR, RRR − CRR, need per ball, RRR vs the initial rate.
- **Wickets:** wickets in hand, tail-in (≥ 7 down), resources (balls × wickets left).
- **Innings stage:** last over, last ball of the innings (~19% wickets in real data).
- **Recent balls:** previous-ball runs and wicket, runs in the last 6 and 12 balls, runs this over.
- **Momentum:** balls since the last boundary, dot streak, previous delivery illegal (free-hit proxy).
- **Batter and bowler this innings:** batter balls faced, runs and strike rate; bowler balls and economy.
- **Players:** batter, bowler and pair target-encoded out-of-fold, plus frequency counts.

To add on the day, depending on the columns:
1. Anything the problem statement highlights (pitch, field, pressure, dew, bowler type, delivery type).
2. A free-hit flag, if no-balls are identifiable. In real data a free hit gives ~2% wickets and ~13% sixes.
3. Bowler type × over and a bowler extras history, since extras are mainly a bowler trait.
4. Non-striker features, and batting position or a tail-ender flag if given.

In real death-over data, LightGBM reaches only macro-F1 ≈ 0.25, and the decision rule adds more than all the
features combined. If the competition data scores far higher, the generator has strong structure: study the
model-family test and the drift report.

## Commands

```bash
src/eda.py      --data data/real [--quick]                          # understand the data (and its traps)
src/train.py    --data data/real --model lgb|xgb|cat|lr --name X    # one model, 5-fold CV
                [--rescale col=f ...] [--drop col ...] [--seeds 3] [--params out/params_lgb.json --lr 0.03]
                [--prune-noise 0.05] [--adv-weight] [--group match_id|none] [--target col] [--lookahead]
src/tune.py     --data data/real --model lgb --minutes 40           # Optuna -> out/params_lgb.json
src/blend.py    out/A out/B out/C --data data/real --name blendX    # blend + re-tune class weights
./run_all.sh    data/real TAG [train args]                          # lgb + cat + blend + check (MODELS="lgb xgb cat" to add xgb)
src/check_submission.py FILE --data data/real [--log PUBLIC_SCORE] # validate before upload, log after
```

Quick iteration: add `--folds 3 --lr 0.15` (about 3× faster, slightly lower scores; compare only like with like).
Every run writes `out/<name>/` (submission, OOF and test probabilities, run.json with settings and git commit)
and appends a line to `out/experiments.csv`.

## How it works

- **Decision rule for macro-F1:** probabilities × per-class weights, tuned by coordinate ascent on OOF and
  averaged over 12 bootstrap resamples. This is the biggest lever (+0.07 over argmax on simulated data,
  +0.06 on real cricket data). Class-weighted training (`--balanced`) *loses* 0.013 after tuning, so don't use it.
- **Models:** LightGBM, XGBoost and CatBoost (Plain boosting, ~5× faster) on the same grouped folds, plus
  an optional multinomial logistic regression with splines (`lr`). Player columns are target-encoded,
  because raw IDs made CatBoost overfit.
- **Blend:** weights fit on OOF log loss, then class weights re-tuned. Stacking was inconclusive (−0.003 to
  +0.002), so it isn't used.
- **Robust to formats:** fuzzy column matching, integer player IDs, "16.3" over notation, cricket-code labels,
  parquet, shuffled test, missing values (tested in `scripts/stress_variants.py`).

## Simulated-data results (`src/make_fake_data.py`, scored with `src/score.py` against known answers)

Clean simulator:

| Version | OOF macro-F1 | Held-out |
|---|---|---|
| Original pipeline (basic features) | 0.217 | 0.217 |
| + sequence and matchup features, LightGBM | 0.272 | 0.274 |
| CatBoost | 0.272 | 0.278 |
| Blend | 0.275 | 0.276 |

Hack4Hack-style simulator (`--noise 0.10 --speed-scale 0.85`: 10% flipped train labels, test speed ×0.85):

| Run | OOF | Held-out |
|---|---|---|
| Plain | 0.2575 | 0.2577 |
| **+ `--rescale ball_speed=0.851`** (from the EDA drift report) | 0.2575 | **0.2776** |
| + rescale + bagged class weights | 0.2575 | 0.2786 |
| + rescale + `--prune-noise 0.08` | 0.2603 | 0.2761 |
| + rescale + `--adv-weight` | 0.2571 | 0.2779 |
| `--adv-weight` without the rescale | 0.2394 | 0.2350 (now blocked by a guard) |
| rescale, CatBoost | 0.2614 | 0.2821 |
| **rescale, blend LightGBM + CatBoost** | **0.2625** | **0.2822** |
| + logistic regression in the blend | 0.2625 | 0.2822 (LR got weight 0) |

## Dress rehearsal (20 Dec, `data/rehearsal`: 245k train rows, real-cricket class mix, 8% wrong labels, hidden ×0.9 scaling)

Followed this README blind:

| Step | Result | Time | Peak RAM |
|---|---|---|---|
| `eda.py` | Found `ball_speed` scaled ×0.900, next-row decode 85%, additive generator | 21 s | 0.5 GB |
| LightGBM + `--rescale` | held-out 0.2766 (OOF 0.2586: noisy train labels make OOF read low) | 4.7 min | 0.85 GB |
| same without the rescale | held-out 0.2642 (**−0.012 for missing the trap**) | 3.9 min | |
| `check_submission.py` | OK | 1 s | |
| run_all (lgb + xgb + cat + blend) | held-out **0.2784**; xgb blend weight 0 (3rd time) → dropped from default | 22 min | 0.85 GB |
