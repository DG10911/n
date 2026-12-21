"""Generic version of make_p6.py: geometric blend of saved runs + macro-F1 decision weights + 2026 class-mix prior.

Prior factors (default for extra and six, as in upload #5) = measured 2026/2025 ratio / the blend's own predicted
2026/2025 ratio. Measured ratio: class mix of the earlier-in-over balls reconstructed from this_over
(2026: test.csv; 2025: train rows weighted M3 x number of later deliveries in the over), see
.context/team/insea/prior_shift2.py.
Predicted ratio: mean test probability / M3-weighted mean 2025 validation probability of the blend.

Usage:
  python src/exp/make_blend_prior.py --name P7 --members '{"F_form":0.32,"rx_lgb":0.32,"F_form_lr":0.18,"P4_lr":0.18}'
  python src/exp/make_blend_prior.py --name P6chk --members '{"F_form":0.32,"P4_lgb":0.32,"F_form_lr":0.18,"P4_lr":0.18}' --fixed-prior
     (--fixed-prior uses upload #5's factors extra .876, six .964 -> reproduces out/P6_all4_prior exactly)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, m3_weights, OUT, D  # noqa: E402
from train import tune_class_weights  # noqa: E402

# measured 2026 / 2025 class mix of reconstructed earlier-in-over balls (prior_shift2.py)
MIX_2025 = {"dot": .2935, "double": .0640, "extra": .0672, "four": .1071, "single": .2814, "six": .1077, "wicket": .0790}
MIX_2026 = {"dot": .2971, "double": .0660, "extra": .0605, "four": .1041, "single": .2825, "six": .1047, "wicket": .0851}
FIXED = {"extra": 0.876, "six": 0.964}


def geo(P, ws):
    l = sum(w * np.log(np.clip(P[r], 1e-12, 1)) for r, w in ws.items())
    e = np.exp(l - l.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--members", required=True)
ap.add_argument("--prior-classes", nargs="*", default=["extra", "six"])
ap.add_argument("--fixed-prior", action="store_true"); ap.add_argument("--no-prior", action="store_true")
a = ap.parse_args()
M = json.loads(a.members)
first = next(iter(M))
ids = np.load(OUT / f"{first}/val_ids.npy", allow_pickle=True)
for r in M:
    assert (np.load(OUT / f"{r}/val_ids.npy", allow_pickle=True) == ids).all(), r
tr = pd.read_csv(D / "train.csv", usecols=["id", "match_id", "innings", "label"]).set_index("id").loc[ids].reset_index()
y = pd.Categorical(tr.label, categories=CLASSES).codes.astype(int); w3 = m3_weights(tr)
V = {r: np.load(OUT / f"{r}/val_proba.npy") for r in M}; T = {r: np.load(OUT / f"{r}/test_proba.npy") for r in M}
pv = geo(V, M)
cw, _ = tune_class_weights(y, pv, n_bags=12, sample_weight=w3)
pt = geo(T, M)
pred_ratio = pt.mean(0) / np.average(pv, axis=0, weights=w3)
meas_ratio = np.array([MIX_2026[c] / MIX_2025[c] for c in CLASSES])
f = np.ones(len(CLASSES))
if not a.no_prior:
    for c in (FIXED if a.fixed_prior else a.prior_classes):
        k = CLASSES.index(c)
        f[k] = FIXED[c] if a.fixed_prior else meas_ratio[k] / pred_ratio[k]
print("class      measured  predicted  factor")
for k, c in enumerate(CLASSES):
    print(f"{c:8s}  {meas_ratio[k]:8.3f}  {pred_ratio[k]:9.3f}  {f[k]:6.3f}")
pt = pt * f; pt /= pt.sum(1, keepdims=True)
te = pd.read_csv(D / "test.csv", usecols=["id"])
o = OUT / a.name; o.mkdir(exist_ok=True)
lab = np.array(CLASSES)[(pt * cw).argmax(1)]
pd.DataFrame({"id": te.id, "label": lab}).to_csv(o / "submission.csv", index=False)
np.save(o / "test_proba.npy", pt); np.save(o / "val_proba.npy", pv); np.save(o / "val_ids.npy", ids)
json.dump({"members": M, "class_weights": cw.tolist(), "prior_factors": dict(zip(CLASSES, f.tolist())),
           "measured_ratio": dict(zip(CLASSES, meas_ratio.round(4).tolist())),
           "predicted_ratio": dict(zip(CLASSES, pred_ratio.round(4).tolist()))}, open(o / "run.json", "w"), indent=1)
print("test label mix:", pd.Series(lab).value_counts(normalize=True).round(3).to_dict())
print("wrote", o / "submission.csv")
