"""Phase 4/7: smoothed hierarchical Markov transition model with backoff (a non-tree model for diversity).
P(y | context) estimated level by level; each level is Dirichlet-smoothed toward its parent:
    p_L(c | ctx_L) = (n_L(ctx_L, c) + beta * p_{L-1}(c | ctx_{L-1})) / (n_L(ctx_L) + beta)
Levels add sequence, field, pitch, situation and finally player context. Writes so_blend-compatible outputs.
Usage: python src/exp/markov.py --valid-season 2025 [--max-season 2025] [--final] --name mk25"""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so_features import CLASSES, base_features, load
from so_train import m3_weights, test_like_weights
from sklearn.metrics import log_loss
from train import macro_f1_fast, tune_class_weights

K = 7
ap = argparse.ArgumentParser()
ap.add_argument("--valid-season", type=int, default=2025); ap.add_argument("--max-season", type=int, default=None)
ap.add_argument("--beta", type=float, default=20); ap.add_argument("--final", action="store_true"); ap.add_argument("--name", required=True)
a = ap.parse_args()
ROOT = Path(__file__).resolve().parents[2]
train, test, players, venues = load(ROOT / "data/real")
if a.max_season: train = train[train.season <= a.max_season].reset_index(drop=True)


def ctx(df):
    X = base_features(df, players, venues)
    seq = df["this_over"].fillna("").str.split()
    seq = [t if t else [pb] for t, pb in zip(seq, df["prev_ball"].astype(str))]
    last2 = pd.Series([" ".join(t[-2:]) for t in seq], index=df.index); last3 = pd.Series([" ".join(t[-3:]) for t in seq], index=df.index)
    press = pd.cut(X["rrr"], [-np.inf, 6, 9, 12, 15, np.inf], labels=False).fillna(-1).astype(int).astype(str)
    wk = pd.cut(df["wickets"], [-1, 3, 6, 8, 10], labels=False).astype(str)
    s = lambda *cols: pd.Series(["|".join(map(str, r)) for r in zip(*cols)], index=df.index)
    L = [df["prev_ball"].astype(str)]
    L.append(s(L[-1], last2)); L.append(s(L[-1], last3)); L.append(s(L[-1], df["field_plan"]))
    L.append(s(L[-1], df["pitch"], df["fielders_out"])); L.append(s(L[-1], df["innings"], df["dew"]))
    L.append(s(L[-1], df["over"], press, wk))
    # player context on top of the situation (batter, then batter x bowler type, then bowler)
    L.append(s(L[3], df["batter_id"])); L.append(s(L[3], df["bowler_id"]))
    return L, X


def fit_predict(df_fit, y_fit, df_app, beta):
    Lf, _ = ctx(df_fit); La, _ = ctx(df_app)
    Y = np.eye(K)[y_fit]; prior = Y.mean(0)
    pf = np.tile(prior, (len(df_fit), 1)); pa = np.tile(prior, (len(df_app), 1))
    chain = [0, 1, 2, 3, 4, 5, 6]
    outs = []
    for i in chain:                                    # situation chain
        pf, pa = level(Lf[i], La[i], Y, pf, pa, beta)
    sit_f, sit_a = pf.copy(), pa.copy()
    # player levels: separate refinements of the level-3 context, combined by log-average with the situation chain
    comps = [sit_a]
    for i in (7, 8):
        _, pa_i = level(Lf[i], La[i], Y, sit_f, sit_a, beta * 2)
        comps.append(pa_i)
    pa = np.exp(np.mean([np.log(np.clip(c, 1e-9, 1)) for c in comps], 0)); pa /= pa.sum(1, keepdims=True)
    return pa


def level(kf, ka, Y, parent_f, parent_a, beta):
    d = pd.DataFrame(Y); d["k"] = kf.values; g = d.groupby("k"); n = g.size(); sm = g.sum()
    # parent prob for each context = mean of parent over the rows in that context (fit side)
    pp = pd.DataFrame(parent_f).groupby(kf.values).mean()
    tab = (sm.values + beta * pp.reindex(sm.index).values) / (n.values[:, None] + beta)
    tab = pd.DataFrame(tab, index=sm.index)
    ra = tab.reindex(ka.values).to_numpy(copy=True); miss = np.isnan(ra[:, 0])
    ra[miss] = parent_a[miss]
    rf = tab.reindex(kf.values).values
    return rf, ra


y = pd.Categorical(train.label, categories=CLASSES).codes.astype(int)
va = (train.season == a.valid_season).values
fit, val = train[~va].reset_index(drop=True), train[va].reset_index(drop=True)
pv = fit_predict(fit, y[~va], val, a.beta)
wv = test_like_weights(base_features(val, players, venues), base_features(test, players, venues))
yv = y[va]
cw, f1 = tune_class_weights(yv, pv, n_bags=12, sample_weight=wv)
ll = log_loss(yv, pv, sample_weight=wv); ll3 = log_loss(yv, pv, sample_weight=m3_weights(val))
print(f"[{a.name}] VALID {a.valid_season}: logloss(cell)={ll:.4f} logloss(M3)={ll3:.4f} F1 tuned={f1:.4f} argmax={macro_f1_fast(yv, pv.argmax(1), K, wv):.4f}")
od = ROOT / "out" / a.name; od.mkdir(parents=True, exist_ok=True)
np.save(od / "val_proba.npy", pv); np.save(od / "val_weights.npy", wv); np.save(od / "val_ids.npy", val["id"].values.astype(str))
meta = dict(args=dict(vars(a), valid_season=a.valid_season), classes=CLASSES, class_weights=cw.tolist(), valid_logloss=ll, valid_f1_tuned=f1)
if a.final:
    pt = fit_predict(train, y, test, a.beta); np.save(od / "test_proba.npy", pt)
    pd.DataFrame({"id": test["id"], "label": np.array(CLASSES)[(pt * cw).argmax(1)]}).to_csv(od / "submission.csv", index=False)
json.dump(meta, open(od / "run.json", "w"), indent=2)
