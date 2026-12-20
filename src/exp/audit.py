"""Phase 0 audit: saved prediction arrays, class order, row alignment, test ids, metric implementation."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sklearn.metrics import f1_score, log_loss
from so_features import CLASSES
from train import macro_f1_fast

D, OUT = Path("data/real"), Path("out")
tr = pd.read_csv(D / "train.csv", usecols=["season", "label"]); te = pd.read_csv(D / "test.csv", usecols=["id"])
ss = pd.read_csv(D / "sample_submission.csv")
assert CLASSES == sorted(CLASSES) and set(tr.label) == set(CLASSES), "class order"
yv = pd.Categorical(tr.loc[tr.season == 2025, "label"], categories=CLASSES).codes.astype(int)
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg)
ok(list(te.id) == list(ss.id), "test.csv id order == sample_submission id order")
w0 = None
for rj in sorted(OUT.glob("*/run.json")):
    r = rj.parent
    if not (r / "val_proba.npy").exists(): continue
    m = json.load(open(rj)); vs = m.get("args", {}).get("valid_season")
    if vs != 2025: continue
    p = np.load(r / "val_proba.npy"); w = np.load(r / "val_weights.npy")
    w0 = w if w0 is None else w0
    good = p.shape == (len(yv), 7) and np.allclose(p.sum(1), 1, atol=1e-6) and np.isfinite(p).all()
    ll = log_loss(yv, p, sample_weight=w)
    perm = log_loss(yv, p[np.random.default_rng(0).permutation(len(p))], sample_weight=w)
    stored = m.get("valid_logloss")
    msg = f"{r.name:14s} shape/sum ok={good} ll={ll:.4f} stored={stored if stored is None else round(stored,4)} shuffled-rows ll={perm:.3f} weights==ref {np.array_equal(w, w0)}"
    ok(good and (stored is None or abs(ll - stored) < 1e-6) and perm > ll + 0.2, msg)
    if (r / "submission.csv").exists() and (r / "test_proba.npy").exists():
        sub = pd.read_csv(r / "submission.csv"); pt = np.load(r / "test_proba.npy")
        cw = np.array(m["class_weights"])
        same = (sub.label.values == np.array(CLASSES)[(pt * cw).argmax(1)]).all()
        ok(list(sub.id) == list(te.id) and same and pt.shape == (30000, 7), f"{r.name:14s} submission ids in test order and labels == argmax(test_proba*cw)")
# blend1 reconstruction from members
b = json.load(open(OUT / "blend1/run.json")); bw = np.array(b["blend_weights"])
mem = [Path(x).name for x in b["runs"]]
pv = sum(wi * np.load(OUT / m_ / "val_proba.npy") for wi, m_ in zip(bw, mem))
pt = sum(wi * np.load(OUT / m_ / "test_proba.npy") for wi, m_ in zip(bw, mem))
ok(np.allclose(pv, np.load(OUT / "blend1/val_proba.npy")) and np.allclose(pt, np.load(OUT / "blend1/test_proba.npy")), "blend1 val/test probs == weighted sum of members")
# metric implementation vs sklearn
pred = (pv * np.array(b["class_weights"])).argmax(1)
a1, a2 = macro_f1_fast(yv, pred, 7, w0), f1_score(yv, pred, average="macro", sample_weight=w0)
b1, b2 = macro_f1_fast(yv, pred, 7), f1_score(yv, pred, average="macro")
ok(abs(a1 - a2) < 1e-9 and abs(b1 - b2) < 1e-9, f"macro_f1_fast == sklearn (weighted {a1:.6f} vs {a2:.6f}; unweighted {b1:.6f} vs {b2:.6f})")
