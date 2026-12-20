"""Phase 5: conditional specialists, cross-fitted on 2025 matches (fit half -> scored half).
Pair (A,B): q = P(A | A or B, x) from a binary LGB on [log blend probs + situation features], trained on fit-half rows
whose label is A or B. New probs keep the pair's mass: P'(A) = (P(A)+P(B)) q', P'(B) = (P(A)+P(B)) (1-q'), where
q' = (1-lam) q_orig + lam q_spec and lam is chosen on the fit half. Extra vs rest: P'(extra) = (1-lam)P + lam e,
other classes rescaled proportionally. Decision rule re-tuned on the fit half every time."""
import sys
import numpy as np, pandas as pd, lightgbm as lgb
from common import *
from so_features import base_features, load

run = sys.argv[1] if len(sys.argv) > 1 else "blend2"
train, test, players, venues = load(D)
v = train[train.season == 2025].reset_index(drop=True)
y = pd.Categorical(v.label, categories=CLASSES).codes.astype(int); w = m3_weights(v)
P = np.load(OUT / run / "val_proba.npy")
Xb = base_features(v, players, venues)
keep = ["ov_last2", "prev_ball", "field_plan", "pitch", "fielders_out", "rrr", "runs_needed", "balls_remaining", "wickets",
        "batter_runs", "batter_balls", "over", "ball", "innings", "dew", "bowl_type", "bat_hand", "boundary_m", "extras_this_over"]
X = Xb[keep].copy()
for c in X.columns:
    if X[c].dtype == object or str(X[c].dtype) == "str": X[c] = X[c].astype("category")
for k, c in enumerate(CLASSES): X[f"lp_{c}"] = np.log(np.clip(P[:, k], 1e-9, 1))
ci = {c: i for i, c in enumerate(CLASSES)}
PAIRS = [("double", "single"), ("wicket", "dot"), ("six", "four")]
prm = dict(objective="binary", learning_rate=0.05, num_leaves=15, min_child_samples=100, feature_fraction=0.7,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=3, seed=0)


def apply_pair(Q, a, b, qs, lam):
    Q = Q.copy(); s = Q[:, a] + Q[:, b]; q0 = Q[:, a] / np.maximum(s, 1e-12)
    q = (1 - lam) * q0 + lam * qs; Q[:, a], Q[:, b] = s * q, s * (1 - q); return Q


def apply_extra(Q, e, lam):
    Q = Q.copy(); k = ci["extra"]; new = (1 - lam) * Q[:, k] + lam * e
    rest = np.delete(np.arange(K), k); Q[:, rest] *= ((1 - new) / np.maximum(1 - Q[:, k], 1e-12))[:, None]; Q[:, k] = new; return Q


def spec_models(A):
    """Train specialists on fit-half rows A; return a function giving specialist outputs for any rows."""
    ms = {}
    for a_, b_ in PAIRS:
        m = A & np.isin(y, [ci[a_], ci[b_]])
        ms[(a_, b_)] = lgb.train(prm, lgb.Dataset(X[m], (y[m] == ci[a_]).astype(int), weight=w[m]), 300)
    ms["extra"] = lgb.train(prm, lgb.Dataset(X[A], (y[A] == ci["extra"]).astype(int), weight=w[A]), 300)
    return ms


LAMS = [0.0, 0.25, 0.5, 0.75, 1.0]
configs = [("none", [])] + [(f"{a}/{b}", [(a, b)]) for a, b in PAIRS] + [("extra", ["extra"]), ("all", [p for p in PAIRS] + ["extra"])]
res = {c[0]: [] for c in configs}
for A, B in match_splits(v.match_id.values, n_rep=3, seed=2):
    # inner split of A: specialists trained on A1, lam + rule chosen on A2 (no reuse of the same rows)
    mids = v.match_id.values; uA = np.unique(mids[A]); rng = np.random.default_rng(3)
    A1 = A & np.isin(mids, rng.choice(uA, len(uA) // 2, replace=False)); A2 = A & ~A1
    ms_in = spec_models(A1); ms_out = spec_models(A)
    for name, parts in configs:
        Q2, QB = P[A2].copy(), P[B].copy()
        for part in parts:
            if part == "extra":
                e2, eB = ms_in["extra"].predict(X[A2]), ms_out["extra"].predict(X[B])
                best = max(LAMS, key=lambda l: macro_f1_fast(y[A2], (apply_extra(Q2, e2, l) * tune_class_weights(y[A2], apply_extra(Q2, e2, l), n_bags=1, sample_weight=w[A2])[0]).argmax(1), K, w[A2]))
                Q2, QB = apply_extra(Q2, e2, best), apply_extra(QB, eB, best)
            else:
                a_, b_ = part; q2, qB = ms_in[part].predict(X[A2]), ms_out[part].predict(X[B])
                best = max(LAMS, key=lambda l: macro_f1_fast(y[A2], (apply_pair(Q2, ci[a_], ci[b_], q2, l) * tune_class_weights(y[A2], apply_pair(Q2, ci[a_], ci[b_], q2, l), n_bags=1, sample_weight=w[A2])[0]).argmax(1), K, w[A2]))
                Q2, QB = apply_pair(Q2, ci[a_], ci[b_], q2, best), apply_pair(QB, ci[a_], ci[b_], qB, best)
        cw, _ = tune_class_weights(y[A], np.vstack([Q2, P[A1]]) if False else Q2, n_bags=12, sample_weight=w[A2]) if False else tune_class_weights(y[A2], Q2, n_bags=12, sample_weight=w[A2])
        res[name].append(macro_f1_fast(y[B], (QB * cw).argmax(1), K, w[B]))
    print("split done", flush=True)
base = np.array(res["none"])
print(f"\n[{run}] held-out macro-F1 (M3-weighted), 6 evaluations; specialists trained on 1/4, lambda+rule on 1/4, scored on 1/2")
for name, s in res.items():
    s = np.array(s); d = s - base
    print(f"  {name:14s} F1 {s.mean():.4f}  diff vs none {d.mean():+.4f} (sd {d.std():.4f}, wins {int((d > 0).sum())}/6)")
