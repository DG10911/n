"""Is the leftover train-vs-test domain AUC (0.572 under M3) ordinary season drift? Same classifier, season vs season."""
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from common import D, m3_weights
tr = pd.read_csv(D / "train.csv"); te = pd.read_csv(D / "test.csv")
for d in (tr, te):
    d["runs_needed"] = d.target - d.score; d["extras_ov"] = d.delivery - d.ball; d["ov_len"] = d.this_over.fillna("").str.split().map(len)
F = ["innings", "over", "ball", "extras_ov", "wickets", "balls_remaining", "score", "runs_needed", "target", "batter_runs", "batter_balls",
     "non_striker_runs", "non_striker_balls", "bowler_balls", "bowler_runs", "bowler_wickets", "fielders_out", "dew", "ov_len"]
C = ["prev_ball", "field_plan", "pitch", "league"]
tr["w"] = 0.0
for s in sorted(tr.season.unique()): m = tr.season == s; tr.loc[m, "w"] = m3_weights(tr[m].reset_index(drop=True))
def auc(A, wa, B, wb):
    X = pd.concat([A[F + C], B[F + C]], ignore_index=True)
    for c in C: X[c] = X[c].astype("category")
    y = np.r_[np.zeros(len(A)), np.ones(len(B))]; sw = np.r_[wa / wa.sum() * len(B), wb]
    grp = np.r_[A.match_id.values, B["match_id"].values if "match_id" in B else B["id"].values]
    oof = np.zeros(len(y))
    for fi, vi in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X, y, grp):
        m = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=31, min_child_samples=200, verbose=-1, num_threads=3, seed=0),
                      lgb.Dataset(X.iloc[fi], y[fi], weight=sw[fi]), 200)
        oof[vi] = m.predict(X.iloc[vi])
    return roc_auc_score(y, oof, sample_weight=sw)
rng = np.random.default_rng(0)
for a_, b_ in [(2024, 2025), (2023, 2025), (2022, 2025)]:
    A = tr[tr.season == a_]; B = tr[tr.season == b_]
    print(f"  M3-weighted {a_} vs M3-weighted {b_}: AUC={auc(A, A.w.values, B, B.w.values / B.w.mean()):.4f}")
A = tr[tr.season < 2026]
print(f"  M3-weighted 2022-25 vs test (reference): AUC={auc(A, A.w.values, te, np.ones(len(te))):.4f}")

for name, wfun in [("M1 uniform", lambda d: np.ones(len(d))), ("M3", lambda d: d.w.values)]:
    print(f"  grouped: {name}-weighted 2022-25 vs test: AUC={auc(A, wfun(A), te, np.ones(len(te))):.4f}")
