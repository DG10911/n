"""Build the rx candidate (P6 recipe with the same-season residual-effect members) from saved runs.
Members/weights via --members name=w,... (default below). Same decision rule and 2026 prior correction as make_p6.py.

Original make_p6 notes:

Members (geometric blend of probabilities): F_form 0.32, P4_lgb 0.32, F_form_lr 0.18, P4_lr 0.18.
Decision weights: tune_class_weights(n_bags=12, seed=0) on the 2025 validation rows with M3 weights.
2026 prior correction on test probabilities: extra x0.876, six x0.964 (2026 class mix measured from the ~77k
earlier-in-over balls in test.csv's this_over vs 2025, divided by the members' own 2026/2025 predicted ratio).

Runs needed first (see docs/SUBMISSIONS.md):
  python src/exp/train_form.py --name F_form --resid-hist --hist-add team team_btype --params '{"num_leaves":15}' --nested-resid --stage1-deterministic --seeds 3
  python src/exp/train_form.py --name F_form_lr --model lr --resid-hist --hist-add team team_btype --nested-resid --stage1-deterministic
  FORM_WEIGHT=all python src/exp/train_form_xf.py --name P4_lgb   (same flags as F_form)
  FORM_WEIGHT=all python src/exp/train_form_xf.py --name P4_lr    (same flags as F_form_lr)
Usage: python src/exp/make_p6.py [--name P6_all4_prior] [--no-prior]
"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASSES, m3_weights, OUT, D  # noqa: E402
from train import tune_class_weights  # noqa: E402

MEMBERS = {"F_form": .32, "rx_lgb": .32, "F_form_lr": .18, "rx_lr": .18}
PRIOR = {"extra": 0.876, "six": 0.964}


def geo(P, ws):
    l = sum(w * np.log(np.clip(P[r], 1e-12, 1)) for r, w in ws.items())
    e = np.exp(l - l.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


ap = argparse.ArgumentParser(); ap.add_argument("--name", default="P7_rx_prior"); ap.add_argument("--no-prior", action="store_true")
ap.add_argument("--members", default="")
a = ap.parse_args()
if a.members:
    MEMBERS = {k: float(v) for k, v in (x.split("=") for x in a.members.split(","))}
ids = np.load(OUT / "F_form/val_ids.npy", allow_pickle=True)
for r in MEMBERS:
    assert (np.load(OUT / f"{r}/val_ids.npy", allow_pickle=True) == ids).all(), r
tr = pd.read_csv(D / "train.csv", usecols=["id", "match_id", "innings", "label"]).set_index("id").loc[ids].reset_index()
y = pd.Categorical(tr.label, categories=CLASSES).codes.astype(int)
V = {r: np.load(OUT / f"{r}/val_proba.npy") for r in MEMBERS}; T = {r: np.load(OUT / f"{r}/test_proba.npy") for r in MEMBERS}
cw, _ = tune_class_weights(y, geo(V, MEMBERS), n_bags=12, sample_weight=m3_weights(tr))
pt = geo(T, MEMBERS)
f = np.ones(len(CLASSES))
if not a.no_prior:
    for c, v in PRIOR.items():
        f[CLASSES.index(c)] = v
pt = pt * f; pt /= pt.sum(1, keepdims=True)
te = pd.read_csv(D / "test.csv", usecols=["id"])
o = OUT / a.name; o.mkdir(exist_ok=True)
pd.DataFrame({"id": te.id, "label": np.array(CLASSES)[(pt * cw).argmax(1)]}).to_csv(o / "submission.csv", index=False)
np.save(o / "test_proba.npy", pt)
json.dump({"members": MEMBERS, "class_weights": cw.tolist(), "prior_factors": dict(zip(CLASSES, f.tolist()))}, open(o / "run.json", "w"), indent=1)
print("wrote", o / "submission.csv")
