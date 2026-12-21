# Uploads (ML Super Over, 21 Dec 2026)

Public scores are from the organizer's leaderboard. sha256 values are of the uploaded CSV. Full log: `out/uploads.csv`
(written by `src/check_submission.py --log`).

| # | time | file | public | sha256 (first 16) | how to rebuild |
|---|---|---|---|---|---|
| 1 | 10:23 | out/blend1/submission.csv | 0.4387 | 09fc2312d1d1443b | README "Reproducing the uploads" |
| 2 | 11:48 | out/cand_lgb_lr/submission.csv | 0.4404 | 76aa2353850861de | `so_blend.py out/F_lgb out/F_lr --name cand_lgb_lr` |
| 3 | 13:27 | out/form_blend/submission.csv | 0.4517 | 350877282bdab6fa | `so_blend.py out/F_form out/F_form_lr --name form_blend` |
| 4 | 15:07 | out/P4_blend/submission.csv | 0.4530 | 06cf82e0d8359aa9 | `so_blend.py out/P4_lgb out/P4_lr --name P4_blend` |
| 5 | 15:22 | out/P6_all4_prior/submission.csv | **0.4533** | 83c4a05af94067f3 | `python src/exp/make_p6.py` (verified byte-identical) |

Member runs:
- F_form: `python src/exp/train_form.py --name F_form --resid-hist --hist-add team team_btype --params '{"num_leaves":15}' --nested-resid --stage1-deterministic --seeds 3`
- F_form_lr: `python src/exp/train_form.py --name F_form_lr --model lr --resid-hist --hist-add team team_btype --nested-resid --stage1-deterministic`
- P4_lgb / P4_lr: the same two commands with `FORM_WEIGHT=all python src/exp/train_form_xf.py` instead of `train_form.py`
  (leak-free 5-fold match cross-fitted same-season form, all-row weights).
- Same-season form features are opt-in extras; FORM_EXTRA / FORM_VERSION env vars are off by default and were off for
  all uploads.
