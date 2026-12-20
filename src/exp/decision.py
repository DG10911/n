"""Phase 1 (+ Phase 2 weighting): decision rules on saved 2025 probabilities, match-grouped cross-tuning.
Every rule is FIT on half the matches and SCORED on the other half (5 random splits x 2 directions)."""
import sys, json
import numpy as np, pandas as pd
from common import *
from scipy.optimize import minimize

run = sys.argv[1] if len(sys.argv) > 1 else "blend1"
tr, v, y = season_frame(2025)
P = np.load(OUT / run / "val_proba.npy")
W_cell = np.load(OUT / "lgb_r15" / "val_weights.npy")
W_m3 = m3_weights(v)
mids = v.match_id.values


def rule_mult(Pf, yf, wf):            # A: bagged multiplicative weights (current)
    w, _ = tune_class_weights(yf, Pf, n_bags=12, sample_weight=wf); return lambda Q: (Q * w).argmax(1)


def affine_fit(Pf, yf, wf, w0, grid=np.linspace(-0.06, 0.06, 49), rounds=3):
    b = np.zeros(K); S0 = Pf * w0
    best = macro_f1_fast(yf, S0.argmax(1), K, wf)
    for _ in range(rounds):
        imp = False
        for c in range(K):
            S = S0 - b; o = S.copy(); o[:, c] = -np.inf; ao, mo = o.argmax(1), o.max(1)
            for g in grid:
                pr = np.where(S0[:, c] - g > mo, c, ao); s = macro_f1_fast(yf, pr, K, wf)
                if s > best + 1e-9: best, b[c], imp = s, g, True
        if not imp: break
    return b


def rule_affine(Pf, yf, wf):          # B: affine a_c p_c - b_c, a from A then additive b by coordinate ascent
    w, _ = tune_class_weights(yf, Pf, n_bags=12, sample_weight=wf)
    b = affine_fit(Pf, yf, wf, w); return lambda Q: (Q * w - b).argmax(1)


def rule_affine_bag(Pf, yf, wf, nb=8):  # D: regularised affine = bootstrap-averaged b, shrunk by 1/2
    w, _ = tune_class_weights(yf, Pf, n_bags=12, sample_weight=wf); rng = np.random.default_rng(1); bs = []
    for _ in range(nb):
        i = rng.integers(0, len(yf), len(yf)); bs.append(affine_fit(Pf[i], yf[i], wf[i], w))
    b = 0.5 * np.mean(bs, 0); return lambda Q: (Q * w - b).argmax(1)


def expected_f1_rule(Q, wq=None, iters=30):
    """C: label-free iterative expected-macro-F1 rule. score_c = (2 p_c - F1_c)/(true_share_c + pred_share_c),
    true share = mean p_c (expected), F1_c from expected TP of current assignment. Needs calibrated probabilities."""
    wq = np.ones(len(Q)) if wq is None else wq; wq = wq / wq.sum()
    ts = (Q * wq[:, None]).sum(0); pred = Q.argmax(1)
    for _ in range(iters):
        ps = np.bincount(pred, weights=wq, minlength=K)
        tp = np.bincount(pred, weights=wq * Q[np.arange(len(Q)), pred], minlength=K)
        f1 = 2 * tp / np.maximum(ts + ps, 1e-12)
        new = ((2 * Q - f1) / (ts + ps + 1e-12)).argmax(1)
        if (new == pred).all(): break
        pred = new
    return pred


def rule_expf1(Pf, yf, wf):           # C: no fitting on labels at all; applied to the scored half's own probabilities
    return lambda Q: expected_f1_rule(Q)


def rule_expf1_w(Pf, yf, wf):         # C': same, but uses the fit-half weights' class mix knowledge via weights at apply
    return None


RULES = {"A mult (current)": rule_mult, "B affine": rule_affine, "D affine bagged+shrunk": rule_affine_bag,
         "C expected-F1 (label-free)": rule_expf1}


def evaluate(fit_w, eval_w, label):
    res = {k: [] for k in RULES}
    for A, B in match_splits(mids, n_rep=5):
        for k, f in RULES.items():
            pr = f(P[A], y[A], fit_w[A])(P[B])
            res[k].append(macro_f1_fast(y[B], pr, K, eval_w[B]))
    base = np.array(res["A mult (current)"])
    print(f"\n[{run}] fit weights={label[0]}, eval weights={label[1]}  (held-out halves, 10 evals)")
    for k, s in res.items():
        s = np.array(s); d = s - base
        print(f"  {k:28s} F1 {s.mean():.4f}   diff vs A {d.mean():+.4f} (sd {d.std():.4f}, wins {int((d > 0).sum())}/10)")
    return res


# calibration check (needed before trusting rule C): weighted reliability per class
print(f"[{run}] calibration (M3-weighted): mean predicted vs observed share per class, and ECE over 10 bins")
for k, c in enumerate(CLASSES):
    p = P[:, k]; o = (y == k).astype(float); w = W_m3
    bins = np.quantile(p, np.linspace(0, 1, 11)); bi = np.clip(np.searchsorted(bins, p, side="right") - 1, 0, 9)
    ece = sum(abs(np.average(p[bi == b], weights=w[bi == b]) - np.average(o[bi == b], weights=w[bi == b])) * w[bi == b].sum() for b in range(10)) / w.sum()
    print(f"  {c:7s} mean p={np.average(p, weights=w):.4f}  observed={np.average(o, weights=w):.4f}  ECE={ece:.4f}")
evaluate(W_cell, W_cell, ("cell", "cell"))
evaluate(W_cell, W_m3, ("cell", "M3"))
evaluate(W_m3, W_m3, ("M3", "M3"))
