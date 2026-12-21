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
| 6 | 18:08 | out/P7_rx/submission.csv | 0.4518 | 57ed0b8f84ae20f8 | `python src/exp/make_blend_prior.py --name P7_rx --members '{"F_form":0.32,"rx_lgb":0.32,"F_form_lr":0.18,"P4_lr":0.18}'` |
| 7 | 18:28 | out/P7_rxlr/submission.csv | 0.4525 | 828278548c607222 | `python src/exp/make_blend_prior.py --name P7_rxlr --members '{"F_form":0.32,"rx_lgb":0.32,"F_form_lr":0.18,"rx_lr":0.18}'` |
| 8 | 20:21 | out/P8_rxd/submission.csv | 0.4516 | c4c36a4ca0f78c54 | rxd_lgb = rx_lgb command with `RX_DEDUP=1`; then `make_blend_prior.py --name P8_rxd --members '{"F_form":0.32,"rxd_lgb":0.32,"F_form_lr":0.18,"rx_lr":0.18}'` |

**Best upload (used for the final ranking): #5 `P6_all4_prior`, public 0.4533.** `make_blend_prior.py --fixed-prior` with P6's
members also rebuilds it byte-identically.

Member runs:
- F_form: `python src/exp/train_form.py --name F_form --resid-hist --hist-add team team_btype --params '{"num_leaves":15}' --nested-resid --stage1-deterministic --seeds 3`
- F_form_lr: `python src/exp/train_form.py --name F_form_lr --model lr --resid-hist --hist-add team team_btype --nested-resid --stage1-deterministic`
- P4_lgb / P4_lr: the same two commands with `FORM_WEIGHT=all python src/exp/train_form_xf.py` instead of `train_form.py`
  (leak-free 5-fold match cross-fitted same-season form, all-row weights).
- rx_lgb / rx_lr (uploads 6–7): the P4_lgb / P4_lr commands with `FORM_WEIGHT=all python src/exp/train_form_rx.py`
  (adds same-season residual player effects from this_over-reconstructed balls, `src/so_form_rx.py`).
- Same-season form features are opt-in extras; FORM_EXTRA / FORM_VERSION env vars are off by default and were off for
  all uploads.
