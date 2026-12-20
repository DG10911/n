"""Blend several runs (out/<name> dirs from train.py) and re-tune class weights for macro-F1.

Usage: python src/blend.py out/lgb1 out/cat1 out/xgb1 --data data/real --name blend1
Blend weights are fit on OOF log loss (smooth, hard to overfit); class weights are then tuned on
the blended OOF for macro-F1.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import f1_score, log_loss

from train import log, prepare, record_experiment, tune_class_weights, write_submission


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--out", default="out")
    ap.add_argument("--name", default="blend")
    a = ap.parse_args()

    runs = [Path(r) for r in a.runs]
    metas = [json.load(open(r / "run.json")) for r in runs]
    oofs = [np.load(r / "oof.npy") for r in runs]
    tps = [np.load(r / "test_proba.npy") for r in runs]
    classes = metas[0]["classes"]
    assert all(m["classes"] == classes for m in metas), "runs have different class lists"

    args0 = metas[0]["args"]
    ctx = prepare(a.data, args0.get("target"), args0.get("id"), args0.get("group"), args0.get("drop", []))
    y = ctx["y"]
    for r, o in zip(runs, oofs):
        log(f"{r.name:>20}: logloss={log_loss(y, o):.4f}  macroF1 argmax={f1_score(y, o.argmax(1), average='macro'):.4f}")

    def blend(z, ps):
        w = np.exp(z) / np.exp(z).sum()
        return sum(wi * p for wi, p in zip(w, ps))

    res = minimize(lambda z: log_loss(y, np.clip(blend(z, oofs), 1e-9, 1)), np.zeros(len(runs)),
                   method="Nelder-Mead", options=dict(maxiter=400))
    bw = np.exp(res.x) / np.exp(res.x).sum()
    oof, pt = blend(res.x, oofs), blend(res.x, tps)
    log("blend weights:", dict(zip([r.name for r in runs], bw.round(3).tolist())))
    cw, f1 = tune_class_weights(y, oof)
    log(f"BLEND OOF logloss={log_loss(y, oof):.4f}  macro-F1 tuned={f1:.4f}")

    od = Path(a.out) / a.name
    od.mkdir(parents=True, exist_ok=True)
    write_submission(ctx, pt, cw, od)
    np.save(od / "oof.npy", oof)
    np.save(od / "test_proba.npy", pt)
    json.dump(dict(args=args0, runs=[str(r) for r in runs], blend_weights=bw.tolist(), classes=classes,
                   weights=cw.tolist(), logloss=log_loss(y, oof), f1_tuned=f1), open(od / "run.json", "w"), indent=2)
    record_experiment(a.out, a.name, "blend", f1, log_loss(y, oof), " + ".join(r.name for r in runs))


if __name__ == "__main__":
    main()
