"""Blend so_train.py runs: weights fit on 2025-validation log loss (test-like weighted), then the
macro-F1 decision rule is re-tuned on the blended validation probabilities.

  python src/so_blend.py out/lgb_a out/cat_a --name blend1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import log_loss

from so_features import CLASSES
from train import log, macro_f1_fast, record_experiment, tune_class_weights

K = len(CLASSES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--name", default="blend")
    ap.add_argument("--out", default="out")
    ap.add_argument("--eval-weight", choices=["saved", "m3"], default="saved",
                    help="saved = the members' val_weights.npy (original); m3 = test-sampling weights (src/exp/sampling.py)")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]
    metas = [json.load(open(r / "run.json")) for r in runs]
    vs = {m["args"]["valid_season"] for m in metas}
    assert len(vs) == 1, "runs validated on different seasons"
    train = pd.read_csv(f"{a.data}/train.csv", usecols=["season", "label"])
    test_ids = pd.read_csv(f"{a.data}/test.csv", usecols=["id"])["id"]
    yv = pd.Categorical(train.loc[train.season == vs.pop(), "label"], categories=CLASSES).codes.astype(int)
    wv = np.load(runs[0] / "val_weights.npy")
    ids = [np.load(r / "val_ids.npy", allow_pickle=True) for r in runs if (r / "val_ids.npy").exists()]
    assert all(np.array_equal(ids[0], i) for i in ids), "members validated on different rows"
    if a.eval_weight == "m3":
        from so_train import m3_weights
        full = pd.read_csv(f"{a.data}/train.csv", usecols=["id", "match_id", "season", "innings"])
        wv = m3_weights(full[full.season == metas[0]["args"]["valid_season"]].reset_index(drop=True))
    pvs = [np.load(r / "val_proba.npy") for r in runs]
    has_test = all((r / "test_proba.npy").exists() for r in runs)
    pts = [np.load(r / "test_proba.npy") for r in runs] if has_test else None
    for r, p in zip(runs, pvs):
        log(f"{r.name:>22}: logloss={log_loss(yv, p, sample_weight=wv):.4f}")

    def mix(z, ps):
        w = np.exp(z) / np.exp(z).sum()
        return sum(wi * p for wi, p in zip(w, ps))

    res = minimize(lambda z: log_loss(yv, np.clip(mix(z, pvs), 1e-9, 1), sample_weight=wv), np.zeros(len(runs)),
                   method="Nelder-Mead", options=dict(maxiter=500))
    bw = np.exp(res.x) / np.exp(res.x).sum()
    pv = mix(res.x, pvs)
    cw, f1 = tune_class_weights(yv, pv, n_bags=12, sample_weight=wv)
    ll = log_loss(yv, pv, sample_weight=wv)
    log("blend weights: " + str(dict(zip([r.name for r in runs], bw.round(3).tolist()))))
    log(f"BLEND VALID: logloss={ll:.4f}  macroF1 tuned={f1:.4f}")
    od = Path(a.out) / a.name
    od.mkdir(parents=True, exist_ok=True)
    np.save(od / "val_proba.npy", pv)
    np.save(od / "val_weights.npy", wv)
    if has_test:
        pt = mix(res.x, pts)
        np.save(od / "test_proba.npy", pt)
        sub = pd.DataFrame({"id": test_ids, "label": np.array(CLASSES)[(pt * cw).argmax(1)]})
        sub.to_csv(od / "submission.csv", index=False)
        log(f"wrote {od / 'submission.csv'}  mix: " + str(sub.label.value_counts(normalize=True).round(3).to_dict()))
    json.dump(dict(args={"valid_season": metas[0]["args"]["valid_season"]}, runs=[str(r) for r in runs],
                   blend_weights=bw.tolist(), class_weights=cw.tolist(), valid_logloss=ll, valid_f1_tuned=f1),
              open(od / "run.json", "w"), indent=2)
    record_experiment(a.out, a.name, "blend", f1, ll, " + ".join(r.name for r in runs))


if __name__ == "__main__":
    main()
