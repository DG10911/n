"""ML Super Over: cross-validated LightGBM tuned for macro-F1.

Usage:
  python src/train.py --data data/real                 # auto-detects id, target, groups
  python src/train.py --data data/real --target outcome --group match_id --seeds 3
Writes out/<run>/submission.csv plus OOF/test probabilities for blending.
"""
import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from features import add_features, frequency_encode, resolve


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


def find_file(d: Path, *keys):
    for p in sorted(d.glob("*.csv")) + sorted(d.glob("*.parquet")):
        if any(k in p.stem.lower() for k in keys):
            return p
    return None


def read(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def tune_class_weights(y, proba, n_rounds=3):
    """Coordinate ascent on per-class multipliers: predict argmax(proba * w), maximize macro-F1."""
    k = proba.shape[1]
    w = np.ones(k)
    best = f1_score(y, proba.argmax(1), average="macro")
    grid = np.exp(np.linspace(np.log(0.25), np.log(6), 41))
    for _ in range(n_rounds):
        improved = False
        for c in range(k):
            for g in grid:
                w2 = w.copy()
                w2[c] = g
                s = f1_score(y, (proba * w2).argmax(1), average="macro")
                if s > best + 1e-6:
                    best, w, improved = s, w2, True
        if not improved:
            break
    return w / w.mean(), best


def oof_target_encode(train_col, test_col, y, folds, n_classes, alpha=20):
    """Per-class smoothed rate of each category. Train rows are encoded from the other folds."""
    prior = np.bincount(y, minlength=n_classes) / len(y)
    Y = np.eye(n_classes)[y]

    def enc(fit_keys, fit_Y, apply_keys):
        d = pd.DataFrame(fit_Y, columns=range(n_classes))
        d["k"] = fit_keys.values
        agg = d.groupby("k", observed=True).agg(["sum", "count"])
        sums = agg.xs("sum", axis=1, level=1)
        cnt = agg.xs("count", axis=1, level=1).iloc[:, 0]
        rates = (sums.values + alpha * prior) / (cnt.values[:, None] + alpha)
        table = pd.DataFrame(rates, index=sums.index)
        out = table.reindex(apply_keys.values).values
        return np.where(np.isnan(out), prior, out)

    tr = np.zeros((len(train_col), n_classes))
    for fit_idx, val_idx in folds:
        tr[val_idx] = enc(train_col.iloc[fit_idx], Y[fit_idx], train_col.iloc[val_idx])
    te = enc(train_col, Y, test_col)
    return tr, te


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--target", default=None)
    ap.add_argument("--id", default=None)
    ap.add_argument("--group", default=None, help="column for grouped CV, e.g. match_id; 'none' to disable")
    ap.add_argument("--drop", nargs="*", default=[], help="columns to exclude from features")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--no-te", action="store_true", help="disable target encoding of high-cardinality columns")
    ap.add_argument("--lookahead", action="store_true", help="use next-ball score deltas (see README)")
    ap.add_argument("--native-highcard", action="store_true",
                    help="also feed high-cardinality columns (players) as native categoricals")
    ap.add_argument("--balanced", action="store_true", help="class-balanced sample weights in training")
    ap.add_argument("--out", default="out")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()

    d = Path(a.data)
    tr_p, te_p, ss_p = find_file(d, "train"), find_file(d, "test"), find_file(d, "sample", "submission")
    log(f"files: train={tr_p} test={te_p} sample={ss_p}")
    train, test = read(tr_p), read(te_p)
    sample = read(ss_p) if ss_p else None
    log(f"train {train.shape}  test {test.shape}")

    # --- id / target detection ---
    id_col = a.id or ("id" if "id" in test.columns else (sample.columns[0] if sample is not None else None))
    target = a.target
    if target is None:
        extra = [c for c in train.columns if c not in test.columns and c != id_col]
        if len(extra) != 1:
            raise SystemExit(f"Can't guess target; columns only in train: {extra}. Pass --target.")
        target = extra[0]
    sub_label_col = sample.columns[1] if sample is not None and sample.shape[1] > 1 else "label"
    log(f"id={id_col}  target={target}")

    classes = np.array(sorted(train[target].astype(str).unique()))
    y = pd.Series(pd.Categorical(train[target].astype(str), categories=classes).codes).values
    K = len(classes)
    log("class balance:", dict(zip(classes.tolist(), np.round(np.bincount(y) / len(y), 3).tolist())))

    # --- features on stacked train+test ---
    n_tr = len(train)
    full = pd.concat([train.drop(columns=[target]), test], ignore_index=True)
    cols = resolve(full.columns)
    log("resolved columns:", cols)
    full = add_features(full, cols, lookahead=a.lookahead)

    group_col = None if (a.group or "").lower() == "none" else (a.group or cols.get("match"))
    drop = set(a.drop) | {id_col}
    if group_col:
        drop.add(group_col)  # match id itself is not a useful feature
    feats = [c for c in full.columns if c not in drop]

    cat_cols = [c for c in feats if full[c].dtype == object or str(full[c].dtype) in ("category", "bool", "string", "str")]
    high_card = [c for c in cat_cols if full[c].nunique() > 30]
    full = frequency_encode(full, high_card)
    for c in cat_cols:
        full[c] = full[c].astype("category")
    feats = [c for c in full.columns if c not in drop]
    log(f"{len(feats)} features; categorical={cat_cols}; high-cardinality={high_card}")

    X, Xt = full.iloc[:n_tr].reset_index(drop=True), full.iloc[n_tr:].reset_index(drop=True)

    # --- CV scheme: group by match only if test matches are unseen in train ---
    groups = None
    if group_col and group_col in train.columns:
        overlap = np.isin(test[group_col].unique(), train[group_col].unique()).mean()
        log(f"group '{group_col}': {overlap:.0%} of test groups also appear in train")
        if overlap < 0.5:
            groups = train[group_col].values

    oof = np.zeros((n_tr, K))
    pt = np.zeros((len(Xt), K))
    best_iters = []
    for seed in range(a.seeds):
        if groups is not None:
            folds = list(StratifiedGroupKFold(a.folds, shuffle=True, random_state=seed).split(X, y, groups))
        else:
            folds = list(StratifiedKFold(a.folds, shuffle=True, random_state=seed).split(X, y))
        use = [c for c in feats if a.native_highcard or a.no_te or c not in high_card]
        Xs, Xts = X[use].copy(), Xt[use].copy()
        if high_card and not a.no_te:
            for c in high_card:
                tr_e, te_e = oof_target_encode(X[c].astype(str), Xt[c].astype(str), y, folds, K)
                for k in range(K):
                    Xs[f"te_{c}_{classes[k]}"] = tr_e[:, k]
                    Xts[f"te_{c}_{classes[k]}"] = te_e[:, k]
        params = dict(
            objective="multiclass", num_class=K, learning_rate=a.lr, num_leaves=a.leaves,
            min_child_samples=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
            lambda_l2=1.0, cat_smooth=20, cat_l2=10, max_cat_to_onehot=8,
            verbose=-1, seed=seed, num_threads=0,
        )
        cw = len(y) / (K * np.bincount(y, minlength=K))
        for f, (ti, vi) in enumerate(folds):
            w = cw[y[ti]] if a.balanced else None
            dtr = lgb.Dataset(Xs.iloc[ti], y[ti], weight=w)
            dva = lgb.Dataset(Xs.iloc[vi], y[vi], reference=dtr)
            m = lgb.train(params, dtr, 5000, valid_sets=[dva],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            oof[vi] += m.predict(Xs.iloc[vi], num_iteration=m.best_iteration) / a.seeds
            pt += m.predict(Xts, num_iteration=m.best_iteration) / (a.folds * a.seeds)
            best_iters.append(m.best_iteration)
            fs = f1_score(y[vi], m.predict(Xs.iloc[vi], num_iteration=m.best_iteration).argmax(1), average="macro")
            log(f"seed {seed} fold {f}: iters={m.best_iteration} macroF1(argmax)={fs:.4f}")
        if seed == 0:
            imp = pd.Series(m.feature_importance("gain"), index=Xs.columns).sort_values(ascending=False)

    f1_argmax = f1_score(y, oof.argmax(1), average="macro")
    w, f1_tuned = tune_class_weights(y, oof)
    log(f"OOF macro-F1 argmax={f1_argmax:.4f}  tuned={f1_tuned:.4f}  weights={dict(zip(classes.tolist(), w.round(2).tolist()))}")
    print(classification_report(y, (oof * w).argmax(1), target_names=classes, digits=3))
    print("top features:\n" + imp.head(20).round(0).to_string())

    # --- write outputs ---
    name = a.name or time.strftime("run_%m%d_%H%M%S")
    od = Path(a.out) / name
    od.mkdir(parents=True, exist_ok=True)
    pred = classes[(pt * w).argmax(1)]
    sub = pd.DataFrame({id_col or "id": test[id_col].values if id_col else np.arange(len(test)),
                        sub_label_col: pred})
    if sample is not None:
        key = sample.columns[0]
        sub = sample[[key]].merge(sub.rename(columns={sub.columns[0]: key}), on=key, how="left")
        assert len(sub) == len(sample) and sub[sub_label_col].notna().all(), "submission ids don't match sample"
    sub.to_csv(od / "submission.csv", index=False)
    np.save(od / "oof.npy", oof)
    np.save(od / "test_proba.npy", pt)
    json.dump(dict(args=vars(a), classes=classes.tolist(), weights=w.tolist(), f1_argmax=f1_argmax,
                   f1_tuned=f1_tuned, best_iters=best_iters, n_features=len(feats), grouped_cv=groups is not None),
              open(od / "run.json", "w"), indent=2)
    log(f"wrote {od/'submission.csv'}  pred dist:", sub[sub_label_col].value_counts(normalize=True).round(3).to_dict())


if __name__ == "__main__":
    main()
