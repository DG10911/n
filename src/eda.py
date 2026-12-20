"""First 10 minutes of release day: understand the data before modelling.

Usage: python src/eda.py --data data/real [--target outcome]
Prints: schema, nulls, class balance, train/test overlap of matches and players, whether the test
file holds consecutive balls (decides if --lookahead is even possible), and adversarial validation
(can a model tell train from test? which columns give it away?).
"""
import argparse

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from features import resolve
from train import find_file, read


def drift_report(train, test, target, cols):
    """Past Hack4Hack datasets always had a deliberate train->test shift (e.g. test speeds x0.82).
    Show per-column drift, and per-group mean ratios that reveal a constant scaling."""
    from scipy.stats import ks_2samp
    skip = {"id", target, cols.get("match")}
    num = [c for c in test.columns if c in train.columns and c not in skip
           and pd.api.types.is_numeric_dtype(train[c]) and train[c].nunique() > 2]
    cat = [c for c in test.columns if c in train.columns and c not in skip
           and not pd.api.types.is_numeric_dtype(train[c]) and train[c].nunique() <= 30]
    rows = []
    for c in num:
        a, b = train[c].dropna(), test[c].dropna()
        rows.append(dict(col=c, train_mean=a.mean(), test_mean=b.mean(),
                         ratio=b.mean() / a.mean() if a.mean() else np.nan,
                         train_std=a.std(), test_std=b.std(), ks=ks_2samp(a, b).statistic))
    if rows:
        r = pd.DataFrame(rows).sort_values("ks", ascending=False)
        print("\n== numeric drift (KS > 0.05 is worth a look; ratio far from 1 = possible scaling)")
        print(r.round(3).to_string(index=False))
        for c in r.loc[r.ks > 0.05, "col"].head(3):
            for g in cat[:3]:
                m = pd.concat([train.groupby(g)[c].mean().rename("train"), test.groupby(g)[c].mean().rename("test")], axis=1)
                m["ratio"] = m.test / m.train
                if m["ratio"].std() < 0.02 and abs(m["ratio"].mean() - 1) > 0.03:
                    print(f"   !! '{c}' is scaled by ~{m['ratio'].mean():.3f} in test in every '{g}' group "
                          f"-> try rescaling it: test['{c}'] /= {m['ratio'].mean():.3f}")
                    break
    print("\n== categorical share drift (largest |test share - train share|)")
    for c in cat:
        d = (test[c].value_counts(normalize=True) - train[c].value_counts(normalize=True)).abs().fillna(1)
        print(f"   {c:20s} max diff {d.max():.3f} at {d.idxmax()!r}")


def artefact_checks(train, test, target):
    """Generator artefacts: id/row order carrying label information, exact duplicates."""
    y = train[target].astype(str)
    if "id" in train.columns:
        dec = pd.qcut(train["id"].rank(method="first"), 10, labels=False)
        tab = pd.crosstab(dec, y, normalize="index")
        spread = (tab.max() - tab.min()).max()
        print(f"\n== label share across id deciles: max spread {spread:.3f} "
              f"({'!! id order carries label info, investigate' if spread > 0.03 else 'looks random'})")
        print(f"   train id range {train['id'].min()}..{train['id'].max()}, test {test['id'].min()}..{test['id'].max()}"
              f" ({'interleaved' if test['id'].min() < train['id'].max() else 'test after train'})")
    feats = [c for c in test.columns if c in train.columns and c != "id"]
    dup_tr = train.duplicated(feats).mean()
    both = pd.concat([train[feats].assign(_s=0), test[feats].assign(_s=1)])
    dup_x = both.duplicated(feats, keep=False) & (both.groupby(feats, dropna=False)["_s"].transform("nunique") > 1)
    print(f"== duplicates: {dup_tr:.2%} of train rows repeat features; {dup_x[both._s == 1].mean():.2%} of test rows "
          f"have an exact feature match in train")
    if dup_tr > 0:
        g = train.assign(_y=y).groupby(feats, dropna=False)["_y"].nunique()
        print(f"   repeated feature rows with conflicting labels: {(g > 1).mean():.2%} (a rough label-noise floor)")


def decode_check(train, target, cols):
    """How much does the NEXT row (lookahead) or the PREVIOUS row (causal) reveal about this ball's label?
    Measured on train, where labels are known. Decides whether the --lookahead question is worth asking."""
    keys = [cols[k] for k in ("match", "innings") if k in cols]
    order = [cols[k] for k in ("over", "ball") if k in cols]
    if not keys or not order or "score" not in cols:
        print("\n== decode check skipped (needs match, over/ball and score columns)")
        return
    t = train.sort_values(keys + order)
    g = t.groupby(keys, sort=False)
    sc = pd.to_numeric(t[cols["score"]], errors="coerce")
    nxt = (g[cols["score"]].shift(-1) - sc).fillna(-99).astype(int).astype(str)
    if "wickets" in cols:
        wk = pd.to_numeric(t[cols["wickets"]], errors="coerce")
        nxt = nxt + "|w" + (g[cols["wickets"]].shift(-1) - wk).fillna(-9).astype(int).astype(str)
    y = t[target].astype(str)
    ct = pd.crosstab(nxt, y)
    acc = ct.max(axis=1).sum() / len(y)
    base = y.value_counts(normalize=True).max()
    print(f"\n== lookahead decode: next-row (score, wicket) change predicts the label with accuracy {acc:.1%} "
          f"(majority-class baseline {base:.1%})")
    # previous-row delta: if THIS decodes the label, the score column is recorded AFTER the ball
    prv = (sc - g[cols["score"]].shift(1)).fillna(-99).astype(int).astype(str)
    ct_p = pd.crosstab(prv, y)
    acc_p = ct_p.max(axis=1).sum() / len(y)
    print(f"   previous-row score change predicts the label with accuracy {acc_p:.1%}")
    if acc_p > base + 0.2:
        print("   !!! the score column already INCLUDES the current ball (post-ball state). f_prev_runs etc. would "
              "be the label itself. Ask organizers; meanwhile shift score/wickets back one row before modelling.")
    if acc > base + 0.2:
        print("   !! the next row nearly reveals the outcome. This is the --lookahead grey area: ask the organizers "
              "(see README) before using it. Top mapping:")
        print(ct.div(ct.sum(1), axis=0).round(2).loc[ct.sum(1).sort_values(ascending=False).index[:8]].to_string())


def model_family_check(train, target, cols, n=40000):
    """Additive (stumps) vs pairwise (depth 2) vs deep trees. If stumps ~ deep, the generator is likely a
    softmax over additive effects: add --model lr to the blend and spend time on the decision rule."""
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedGroupKFold
    t = train.sample(min(n, len(train)), random_state=0)
    y = pd.Categorical(t[target].astype(str)).codes
    X = t.drop(columns=[target] + [c for c in ("id", cols.get("match")) if c and c in t.columns])
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
    groups = t[cols["match"]] if "match" in cols else np.arange(len(t))
    folds = list(StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X, y, groups))
    K = len(set(y))
    print(f"\n== model family test ({len(t)} rows, 3-fold, log loss; lower is better; prior = "
          f"{log_loss(y, np.tile(np.bincount(y) / len(y), (len(y), 1))):.4f})")
    for name, prm, rounds in [("stumps (additive)", dict(num_leaves=2), 800), ("depth-2 (pairwise)", dict(max_depth=2, num_leaves=3), 500),
                              ("deep (31 leaves)", dict(num_leaves=31, min_child_samples=50), 300)]:
        oof = np.zeros((len(y), K))
        for ti, vi in folds:
            m = lgb.train(dict(objective="multiclass", num_class=K, learning_rate=0.05, verbose=-1, cat_smooth=20,
                               feature_fraction=0.8, **prm),
                          lgb.Dataset(X.iloc[ti], y[ti]), rounds, valid_sets=[lgb.Dataset(X.iloc[vi], y[vi])],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
            oof[vi] = m.predict(X.iloc[vi], num_iteration=m.best_iteration)
        print(f"   {name:20s} {log_loss(y, oof):.4f}")
    print("   -> stumps within ~0.003 of deep: additive generator, try --model lr in the blend. "
          "Deep clearly best: interactions matter, stay with GBDT + features.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--target")
    ap.add_argument("--quick", action="store_true", help="skip the ~2 min model-family test")
    a = ap.parse_args()
    from pathlib import Path
    d = Path(a.data)
    train, test = read(find_file(d, "train")), read(find_file(d, "test"))
    ss = find_file(d, "sample", "submission")
    target = a.target or next(c for c in train.columns if c not in test.columns)
    pd.set_option("display.width", 200, "display.max_columns", 50)

    print(f"== shapes: train {train.shape}, test {test.shape}; target = '{target}'")
    if ss:
        s = read(ss)
        print(f"== sample submission {s.shape}, columns {list(s.columns)}, labels seen: {s.iloc[:, 1].unique()[:10]}")
    print("\n== columns")
    info = pd.DataFrame({"dtype": train.dtypes.astype(str), "nunique": train.nunique(),
                         "null%": (train.isna().mean() * 100).round(1),
                         "test_null%": (test.reindex(columns=train.columns).isna().mean() * 100).round(1),
                         "example": train.iloc[0]})
    print(info.to_string())
    print("\n== target balance\n" + train[target].value_counts(normalize=True).round(4).to_string())

    cols = resolve(test.columns)
    print("\n== resolved cricket columns:", cols)
    for k in ("match", "batter", "bowler"):
        if k in cols:
            c = cols[k]
            print(f"   {k:7s} '{c}': {np.isin(test[c].unique(), train[c].unique()).mean():.0%} of test values seen in train")

    if "match" in cols and "over" in cols and "ball" in cols:
        keys = [cols[k] for k in ("match", "innings") if k in cols]
        t = test.sort_values(keys + [cols["over"], cols["ball"]])
        per = t.groupby(keys).size()
        print(f"\n== test balls per innings: median {per.median():.0f}, max {per.max()} (30 = full death overs)")
        if "score" in cols:
            nxt = t.groupby(keys)[cols["score"]].shift(-1) - t[cols["score"]]
            print(f"   next-row score delta values: {nxt.value_counts().head(8).to_dict()}")
            print("   -> if this looks like {0,1,2,4,6} counts, consecutive balls are present and --lookahead is possible")

    drift_report(train, test, target, cols)
    artefact_checks(train, test, target)
    decode_check(train, target, cols)
    if not a.quick:
        model_family_check(train, target, cols)

    # adversarial validation
    # split by match so the model can't just recognise which match a row came from
    mcol = cols.get("match")
    feats = [c for c in test.columns if c in train.columns and c not in ("id", mcol)]
    X = pd.concat([train[feats], test[feats]], ignore_index=True)
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category")
    z = np.r_[np.zeros(len(train)), np.ones(len(test))]
    oof = np.zeros(len(z))
    imp = 0
    if mcol:
        g = pd.concat([train[mcol].astype(str), "t_" + test[mcol].astype(str)], ignore_index=True)
        splits = StratifiedGroupKFold(3, shuffle=True, random_state=0).split(X, z, g)
    else:
        splits = StratifiedKFold(3, shuffle=True, random_state=0).split(X, z)
    for ti, vi in splits:
        m = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=31, verbose=-1),
                      lgb.Dataset(X.iloc[ti], z[ti]), 200)
        oof[vi] = m.predict(X.iloc[vi])
        imp = imp + pd.Series(m.feature_importance("gain"), index=feats)
    auc = roc_auc_score(z, oof)
    print(f"\n== adversarial validation AUC = {auc:.3f}  (0.5 = train and test look alike)")
    print("   top columns separating them:\n" + (imp / imp.sum()).sort_values(ascending=False).head(8).round(3).to_string())
    if auc > 0.6:
        print("   -> shift detected. IDs/time-like columns at the top should be dropped (--drop) or the "
              "CV should mimic the split (e.g. --group).")


if __name__ == "__main__":
    main()
