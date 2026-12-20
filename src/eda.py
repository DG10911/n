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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--target")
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
