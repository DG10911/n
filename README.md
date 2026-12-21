# ML Super Over

Predict each T20 death-over delivery (overs 16–20): dot / single / double / four / six / wicket / extra.
Scored on **macro-F1**. Round: **Mon 21 Dec, 10:00 AM → 10:00 PM IST**. Results Tue 22 Dec, 6 PM.

## The real data (released 20 Dec) and what it means

- `train.csv`: 256,529 balls from seasons 2022–2025 (~64k per season), 4 leagues, 40 teams, 36 venues.
  `test.csv`: 30,000 balls from season 2026, **one random ball per match, shuffled, no match_id**.
  Side tables: `players.csv`, `venues.csv`, `teams.csv`.
- Each row already carries the in-match state: score, wickets, target, batter/bowler figures so far,
  `this_over` (the over so far, e.g. `1 . W`), `prev_ball`, field plan, dew, pitch. Rows can't be linked to each
  other, so there is **no sequence/lookahead trick**. Everything comes from the row itself plus player history.
- **New season, unseen players:** 10.5% of test batters and 11.5% of test bowlers never appear in train.
  Validating on 2025 with 2022–24 as history gives a similar share (13–14%), so **validation = train on 2022–24,
  score on 2025**, and the final model refits on all four seasons.
- Label mix: dot 31%, single 28%, six 12%, four 11%, wicket 8%, double 6%, extra 4.5%. Stable across seasons.
- Strong "read the game" signals in this data: after a wicket another wicket is 26% likely (8% base); after a six,
  another six 34%; after a wide, an extra 23%; dew doubles extras; 5 fielders out → sixes 16% (6% with 4 out);
  flat pitch → more sixes; green pitch → more wickets. Batting team has a stable style effect (batters never
  change team).

## Real-data pipeline (`src/so_*.py`)

```bash
# one model: validate on 2025, then refit on all seasons and write out/NAME/submission.csv
.venv/bin/python src/so_train.py --name lgb_r15 --resid-hist --params '{"num_leaves":15}'   # ~16 min
.venv/bin/python src/so_train.py --name cat_r --model cat --resid-hist                         # CatBoost
#   --no-final        validation only (~6 min), for experiments
#   --seeds 3         average 3 seeds in the final model
#   --hist-add team team_btype bat_after   opt-in extra history keys
#   --drop COL ...    drop features;  --params JSON  LightGBM/CatBoost overrides (no spaces in the JSON)
# blend runs: weights fit on 2025 log loss, decision rule re-tuned
.venv/bin/python src/so_blend.py out/lgb_r15 out/cat_r --name blend1
# always before uploading
.venv/bin/python src/check_submission.py out/blend1/submission.csv --data data/real
# after the score appears
.venv/bin/python src/check_submission.py out/blend1/submission.csv --data data/real --log 0.xxxx
# several validation-only experiments in a row:  scripts/so_queue.sh 'name|args' 'name2|args' ...
```

How it works:
- **Features** (`so_features.py`): game state (runs needed, required/current rate, balls and wickets left,
  resources), the over so far parsed from `this_over` (dots, boundaries, wides, last two balls, streaks),
  batter/non-striker/bowler figures in this innings, venue (boundary size, altitude, dew-prone), player profiles
  (role, age, experience, hand, bowling style, career rates) and matchups (hand vs style, field plan vs
  bowler type).
- **Player history:** per batter, bowler, non-striker, batter×bowler type, bowler×hand, bowler×field plan,
  batter×bowler, venue and bowler×previous ball, the smoothed outcome mix from *other seasons* (so a player's own
  season never leaks, and some players look new, exactly like 2026).
- **Residual player effects** (`--resid-hist`): a situation-only model first predicts each ball from the game
  state alone; a player's effect is then how far their real outcomes ran above or below that expectation.
  This separates "who" from "when" and was the biggest single gain (log loss 1.2967 → 1.2915).
- **Decision rule for macro-F1:** probabilities × per-class weights tuned on 2025 (bootstrap-averaged), with
  2025 rows reweighted to match the test mix of innings, over and wickets. This lifts F1 from about 0.385 to 0.43
  by making the model call doubles, extras and wickets.

## Results on 2025 validation

| Run | Log loss | Macro-F1 (tuned) |
|---|---|---|
| Baseline LightGBM, 63 leaves | 1.2988 | 0.4251 |
| 31 leaves | 1.2967 | 0.4286 |
| 15 leaves | 1.2949 | 0.4275 |
| + residual player effects, 31 leaves | 1.2923 | 0.4298 |
| + residual player effects, 15 leaves (`lgb_r15`) | 1.2915 | 0.4299 |
| CatBoost + residual player effects (`cat_r`) | 1.2925 | 0.4275 |
| + team history (`--hist-add team team_btype`) | 1.2905 | 0.4297 |
| batter × previous ball history (`--hist-add bat_after`) | 1.2918 | 0.4300 |
| **Blend: lgb_r15 0.38 + lgb_r31 0.17 + cat_r 0.45 (`blend1`)** | **1.2887** | **0.4310** |

Within noise (±0.003 F1), so not used: dropping single history keys, smoothing 10 or 100, 127 leaves,
`min_child_samples` 50, `feature_fraction` 0.8, `lambda_l2` 1. Log loss is the steadier yardstick; F1 on one
season moves by ±0.003 from noise alone.

## Reproducing the uploads

Each run writes `out/NAME/run.json` with its exact settings and git commit. Data goes in `data/real/`
(unzipped organizer files). Runs are deterministic for a given commit and seed.

```bash
# blend1  (2025 validation: log loss 1.2887, macro-F1 0.4310)
.venv/bin/python src/so_train.py --name lgb_r15 --resid-hist --params '{"num_leaves":15}'
.venv/bin/python src/so_train.py --name lgb_r31 --resid-hist --params '{"num_leaves":31}'
.venv/bin/python src/so_train.py --name cat_r --model cat --resid-hist
.venv/bin/python src/so_blend.py out/lgb_r15 out/lgb_r31 out/cat_r --name blend1
# blend2  = blend1's runs + the same three with team history (and 3 seeds for lgb_r15t): scripts/so_overnight.sh
```

### Best upload: #5 `P6_all4_prior` (public 0.4533)

Four member runs (each ~25–35 min on 8 cores / 8 GB; run them one at a time), then a deterministic blend.
Same-season 2026 form comes only from columns of the organizer's `test.csv` (no outside data).

```bash
P='{"num_leaves":15}'
.venv/bin/python src/exp/train_form.py --name F_form --resid-hist --hist-add team team_btype --params "$P" --nested-resid --stage1-deterministic --seeds 3
.venv/bin/python src/exp/train_form.py --name F_form_lr --model lr --resid-hist --hist-add team team_btype --nested-resid --stage1-deterministic
FORM_WEIGHT=all .venv/bin/python src/exp/train_form_xf.py --name P4_lgb --resid-hist --hist-add team team_btype --params "$P" --nested-resid --stage1-deterministic --seeds 3
FORM_WEIGHT=all .venv/bin/python src/exp/train_form_xf.py --name P4_lr --model lr --resid-hist --hist-add team team_btype --nested-resid --stage1-deterministic
.venv/bin/python src/exp/make_p6.py          # -> out/P6_all4_prior/submission.csv (sha256 83c4a05af94067f3…)
```

`make_p6.py` takes a geometric blend (F_form .32, P4_lgb .32, F_form_lr .18, P4_lr .18). It tunes macro-F1 class weights on
2025 (M3 test-like weights), scales test probabilities by the 2026 class-mix prior (extra ×0.876, six ×0.964) and renormalises.
Rebuilt from the saved member outputs, it reproduced the uploaded file byte for byte. Environment: Python 3.12.4, `requirements-lock.txt`
(lightgbm 4.7.0, scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2). Upload log with hashes: `docs/SUBMISSIONS.md`.

## The day, hour by hour

The PDF says 5 uploads a day, the organizer email says 10. Plan for 5. The leaderboard refreshes every
15 minutes; your final rank is the private score (≈70% of test) of your best public upload.

| Time (IST) | Do | Upload |
|---|---|---|
| 10:00 | `check_submission.py` on the best file ready from tonight | **#1** best single model or blend |
| 10:20 | Log the public score (`--log`). Compare with its 2025 tuned F1 (results table above) | |
| 10:30–16:00 | Experiments with `--no-final` (~6 min each), one change at a time. Keep what lowers log loss | |
| 16:00 | Full runs of the best LightGBM and CatBoost settings, then `so_blend.py` | **#2** if 2025 F1 beats #1 by > 0.003 |
| 18:30 | Final: best settings with `--seeds 3` (~45 min), blend | **#3** |
| 21:00 | Spare: a fix, or a clearly better blend only | #4–5 by **21:30** |
| **21:30** | Commit, push to GitHub, submit the link in the Submission tab | |

Upload discipline:
- Public-score noise on ~9,000 rows is about ±0.005. Ignore public differences under ~0.01 and choose by 2025
  validation.
- Only upload files you'd accept as final: a lucky public score gets locked in as your final.
- `check_submission.py` before every upload, `--log` the score after: it records the file hash and git commit
  that prize verification needs.


---

# Appendix: the generic pipeline built before the data was released

Everything below describes `src/train.py`, `src/eda.py`, `src/blend.py`, `src/tune.py` and `run_all.sh`, built and
tested on simulated data before release. The real data turned out to be season-based with no lookahead, so the
real-data scripts above (`src/so_*.py`) are what to use.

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
