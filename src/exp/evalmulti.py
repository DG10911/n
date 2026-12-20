"""Phase 3/8: evaluate candidates on chronological OOF seasons (2024: fit 2022-23; 2025: fit 2022-24) under M3
test-sampling weights. A candidate = one run per season, or a blend of members (weights fitted on pooled OOF).
  python src/exp/evalmulti.py --ref r15_team,c24_base --cand m3:m3_25,m3_24 --cand dyn:dyn_25,dyn_24
  python src/exp/evalmulti.py --ref ... --blend "b:lgbA_25+catA_25,lgbA_24+catA_24"
Cross-tuned F1: class weights (and blend weights) fitted on half the matches of BOTH seasons, scored on the rest."""
import argparse, json
import numpy as np, pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss, precision_recall_fscore_support
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True); ap.add_argument("--cand", action="append", default=[])
ap.add_argument("--blend", action="append", default=[]); ap.add_argument("--seasons", default="2025,2024")
ap.add_argument("--splits", type=int, default=3)
a = ap.parse_args()
SEAS = [int(x) for x in a.seasons.split(",")]
full = pd.read_csv(D / "train.csv", usecols=["id", "match_id", "season", "innings", "label", "batter_id", "bowler_id"])
V = {}
for s in SEAS:
    v = full[full.season == s].reset_index(drop=True); prev = full[full.season < s]
    V[s] = dict(v=v, y=pd.Categorical(v.label, categories=CLASSES).codes.astype(int), w=m3_weights(v),
                ub=~v.batter_id.isin(set(prev.batter_id)).values, uw=~v.bowler_id.isin(set(prev.bowler_id)).values,
                mid=(str(s) + "_" + v.match_id).values)


def load_run(name, s):
    p = np.load(OUT / name / "val_proba.npy")
    ids = OUT / name / "val_ids.npy"
    if ids.exists(): assert (np.load(ids, allow_pickle=True) == V[s]["v"].id.values.astype(str)).all(), f"{name} rows"
    assert len(p) == len(V[s]["y"]), f"{name}: {len(p)} rows vs season {s}"
    return p


def mix(z, ps): w = np.exp(z) / np.exp(z).sum(); return sum(wi * p for wi, p in zip(w, ps))


def fit_blend(Ps, y, w):
    if len(Ps) == 1: return np.zeros(1)
    return minimize(lambda z: log_loss(y, np.clip(mix(z, Ps), 1e-9, 1), sample_weight=w), np.zeros(len(Ps)),
                    method="Nelder-Mead", options=dict(maxiter=400)).x


def candidate(spec):
    """spec 'label:A_25+B_25,A_24+B_24' -> pooled arrays and per-member list."""
    lab, rest = spec.split(":"); per = rest.split(",")
    mem = {s: [load_run(r, s) for r in grp.split("+")] for s, grp in zip(SEAS, per)}
    return lab, mem


Y = np.concatenate([V[s]["y"] for s in SEAS]); W = np.concatenate([V[s]["w"] for s in SEAS])
MID = np.concatenate([V[s]["mid"] for s in SEAS]); SEASON = np.concatenate([np.full(len(V[s]["y"]), s) for s in SEAS])
UB = np.concatenate([V[s]["ub"] for s in SEAS]); UW = np.concatenate([V[s]["uw"] for s in SEAS])


def assess(lab, mem):
    Ps = [np.concatenate([mem[s][i] for s in SEAS]) for i in range(len(mem[SEAS[0]]))]
    z = fit_blend(Ps, Y, W); P = mix(z, Ps)
    cw, f1_in = tune_class_weights(Y, P, n_bags=12, sample_weight=W)
    pred = (P * cw).argmax(1)
    # cross-tuned: fit blend + class weights on half the matches (pooled seasons), score the other half
    xs = []
    for A, B in match_splits(MID, n_rep=a.splits, seed=1):
        zA = fit_blend([p[A] for p in Ps], Y[A], W[A]); PA, PB = mix(zA, [p[A] for p in Ps]), mix(zA, [p[B] for p in Ps])
        cA, _ = tune_class_weights(Y[A], PA, n_bags=12, sample_weight=W[A])
        xs.append(macro_f1_fast(Y[B], (PB * cA).argmax(1), K, W[B]))
    r = dict(cand=lab, blend_w=np.round(np.exp(z) / np.exp(z).sum(), 3).tolist(), ll=log_loss(Y, P, sample_weight=W),
             f1_in=f1_in, f1_x=np.mean(xs), f1_x_sd=np.std(xs), f1_unw=macro_f1_fast(Y, pred, K))
    for s in SEAS:
        m = SEASON == s
        r[f"ll_{s}"] = log_loss(Y[m], P[m], sample_weight=W[m]); r[f"f1_{s}"] = macro_f1_fast(Y[m], pred[m], K, W[m])
    for nm, m in [("known", ~UB & ~UW), ("unseen_bat", UB & ~UW), ("unseen_bowl", ~UB & UW), ("both_unseen", UB & UW)]:
        r[f"f1_{nm}"] = macro_f1_fast(Y[m], pred[m], K, W[m]) if m.sum() > 200 else np.nan
    r["wkt_p_vs_obs"] = f"{np.average(P[:, 6], weights=W):.4f}/{np.average(Y == 6, weights=W):.4f}"
    pr, rc, f, _ = precision_recall_fscore_support(Y, pred, labels=range(K), sample_weight=W, zero_division=0)
    r["per_class_f1"] = dict(zip(CLASSES, np.round(f, 3).tolist()))
    return r, pred, P


rows, preds = [], {}
specs = [("REF:" + a.ref.replace(",", ",") if ":" not in a.ref else a.ref)] + a.cand + a.blend
for sp in specs:
    lab, mem = candidate(sp)
    r, pred, P = assess(lab, mem); rows.append(r); preds[lab] = pred
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
ref = preds[rows[0]["cand"]]
print("\nPaired match-level bootstrap of pooled M3-weighted F1 vs REF (in-sample rules), 95% CI; disagreement with REF:")
for r in rows[1:]:
    m, lo, hi = paired_boot(Y, preds[r["cand"]], ref, W, MID, n=300)
    print(f"  {r['cand']:14s} {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]   disagreement {np.mean(preds[r['cand']] != ref):.3f}")
T = pd.DataFrame(rows).set_index("cand")
cols = ["ll", "f1_in", "f1_x", "f1_x_sd", "f1_unw"] + [f"ll_{s}" for s in SEAS] + [f"f1_{s}" for s in SEAS] + ["f1_known", "f1_unseen_bat", "f1_unseen_bowl", "f1_both_unseen", "wkt_p_vs_obs", "blend_w"]
pd.set_option("display.width", 300); print("\n" + T[cols].round(4).to_string())
