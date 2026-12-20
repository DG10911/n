"""ML Super Over: cross-validated GBDT (LightGBM / CatBoost / XGBoost) tuned for macro-F1.

Usage:
  python src/train.py --data data/real --model lgb --name lgb1
  python src/train.py --data data/real --model cat --name cat1 --seeds 2
  python src/blend.py out/lgb1 out/cat1            # blend + final class-weight tuning
Each run writes out/<name>/{submission.csv, oof.npy, test_proba.npy, run.json}.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from features import add_features, frequency_encode, resolve


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------------------- data

def find_file(d: Path, *keys):
    for p in sorted(d.glob("*.csv")) + sorted(d.glob("*.parquet")):
        if any(k in p.stem.lower() for k in keys):
            return p
    return None


def read(p: Path) -> pd.DataFrame:
    return pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)


def prepare(data_dir, target=None, id_col=None, group=None, drop=(), lookahead=False):
    """Load files, build features, return everything the models need in a dict."""
    d = Path(data_dir)
    tr_p, te_p, ss_p = find_file(d, "train"), find_file(d, "test"), find_file(d, "sample", "submission")
    log(f"files: train={tr_p} test={te_p} sample={ss_p}")
    train, test = read(tr_p), read(te_p)
    sample = read(ss_p) if ss_p else None
    log(f"train {train.shape}  test {test.shape}")

    id_col = id_col or ("id" if "id" in test.columns else (sample.columns[0] if sample is not None else None))
    if target is None:
        extra = [c for c in train.columns if c not in test.columns and c != id_col]
        if len(extra) != 1:
            raise SystemExit(f"Can't guess target; columns only in train: {extra}. Pass --target.")
        target = extra[0]
    sub_label_col = sample.columns[1] if sample is not None and sample.shape[1] > 1 else "label"
    log(f"id={id_col}  target={target}")

    classes = np.array(sorted(train[target].astype(str).unique()))
    y = pd.Categorical(train[target].astype(str), categories=classes).codes.astype(int)
    log("class balance:", dict(zip(classes.tolist(), np.round(np.bincount(y) / len(y), 3).tolist())))

    n_tr = len(train)
    full = pd.concat([train.drop(columns=[target]), test], ignore_index=True)
    cols = resolve(full.columns)
    log("resolved columns:", cols)
    full = add_features(full, cols, lookahead=lookahead)

    group_col = None if (group or "").lower() == "none" else (group or cols.get("match"))
    drop = set(drop) | {id_col}
    if group_col:
        drop.add(group_col)
    feats = [c for c in full.columns if c not in drop]
    cat_cols = [c for c in feats if full[c].dtype == object
                or str(full[c].dtype) in ("category", "bool", "string", "str")]
    high_card = [c for c in cat_cols if full[c].nunique() > 30]
    full = frequency_encode(full, high_card)
    for c in cat_cols:
        full[c] = full[c].astype(str).astype("category")
    feats = [c for c in full.columns if c not in drop]
    log(f"{len(feats)} features; categorical={cat_cols}; high-cardinality={high_card}")

    groups = None
    if group_col and group_col in train.columns:
        overlap = np.isin(test[group_col].unique(), train[group_col].unique()).mean()
        log(f"group '{group_col}': {overlap:.0%} of test groups also appear in train")
        if overlap < 0.5:
            groups = train[group_col].values

    return dict(
        train=train, test=test, sample=sample, id_col=id_col, target=target, sub_label_col=sub_label_col,
        classes=classes, y=y, K=len(classes), feats=feats, cat_cols=cat_cols, high_card=high_card,
        groups=groups, X=full.iloc[:n_tr].reset_index(drop=True), Xt=full.iloc[n_tr:].reset_index(drop=True),
    )


def make_folds(ctx, n_folds, seed):
    X, y = ctx["X"], ctx["y"]
    if ctx["groups"] is not None:
        return list(StratifiedGroupKFold(n_folds, shuffle=True, random_state=seed).split(X, y, ctx["groups"]))
    return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(X, y))


def oof_target_encode(train_col, test_col, y, folds, n_classes, alpha=20):
    """Per-class smoothed outcome rate per category. Train rows are encoded from the other folds."""
    prior = np.bincount(y, minlength=n_classes) / len(y)
    Y = np.eye(n_classes)[y]

    def enc(fit_keys, fit_Y, apply_keys):
        d = pd.DataFrame(fit_Y, columns=range(n_classes))
        d["k"] = fit_keys.values
        g = d.groupby("k", observed=True)
        sums, cnt = g.sum(), g.size()
        rates = (sums.values + alpha * prior) / (cnt.values[:, None] + alpha)
        out = pd.DataFrame(rates, index=sums.index).reindex(apply_keys.values).values
        return np.where(np.isnan(out), prior, out)

    tr = np.zeros((len(train_col), n_classes))
    for fit_idx, val_idx in folds:
        tr[val_idx] = enc(train_col.iloc[fit_idx], Y[fit_idx], train_col.iloc[val_idx])
    return tr, enc(train_col, Y, test_col)


def build_matrices(ctx, folds, keep_raw_highcard=False, use_te=True):
    hc = ctx["high_card"]
    use = [c for c in ctx["feats"] if keep_raw_highcard or not use_te or c not in hc]
    Xs, Xts = ctx["X"][use].copy(), ctx["Xt"][use].copy()
    if use_te:
        for c in hc:
            tr_e, te_e = oof_target_encode(ctx["X"][c].astype(str), ctx["Xt"][c].astype(str),
                                           ctx["y"], folds, ctx["K"])
            for k, name in enumerate(ctx["classes"]):
                Xs[f"te_{c}_{name}"] = tr_e[:, k]
                Xts[f"te_{c}_{name}"] = te_e[:, k]
    return Xs, Xts


# ----------------------------------------------------------------------------- models

def default_params(model, K, seed, lr):
    if model == "lgb":
        return dict(objective="multiclass", num_class=K, learning_rate=lr, num_leaves=63,
                    min_child_samples=40, feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1,
                    lambda_l2=1.0, cat_smooth=20, cat_l2=10, max_cat_to_onehot=8,
                    verbose=-1, seed=seed, num_threads=0, deterministic=True, force_row_wise=True)
    if model == "xgb":
        return dict(objective="multi:softprob", num_class=K, eta=lr, max_depth=6, min_child_weight=5,
                    subsample=0.8, colsample_bytree=0.7, reg_lambda=1.0, tree_method="hist",
                    max_cat_to_onehot=8, eval_metric="mlogloss", seed=seed, nthread=0)
    if model == "cat":
        # Plain boosting + no categorical combinations: ~5x faster than CatBoost defaults on 7 classes
        return dict(loss_function="MultiClass", learning_rate=max(lr * 3, 0.15), depth=6, l2_leaf_reg=3,
                    boosting_type="Plain", max_ctr_complexity=1, border_count=128, one_hot_max_size=10,
                    random_seed=seed, thread_count=-1, verbose=0, allow_writing_files=False,
                    used_ram_limit="3gb")
    raise ValueError(model)


def fit_fold(model, params, Xtr, ytr, Xva, yva, w=None):
    """Train one fold. Returns (predict_fn, best_iteration)."""
    if model == "lgb":
        import lightgbm as lgb
        dtr = lgb.Dataset(Xtr, ytr, weight=w)
        m = lgb.train(params, dtr, 10000, valid_sets=[lgb.Dataset(Xva, yva, reference=dtr)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        return (lambda X: m.predict(X, num_iteration=m.best_iteration)), m.best_iteration
    if model == "xgb":
        import xgboost as xgb
        dtr = xgb.DMatrix(Xtr, ytr, weight=w, enable_categorical=True)
        dva = xgb.DMatrix(Xva, yva, enable_categorical=True)
        m = xgb.train(params, dtr, 10000, evals=[(dva, "va")], early_stopping_rounds=100, verbose_eval=False)
        it = (0, m.best_iteration + 1)
        return (lambda X: m.predict(xgb.DMatrix(X, enable_categorical=True), iteration_range=it)), m.best_iteration
    if model == "cat":
        from catboost import CatBoostClassifier, Pool
        cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
        conv = lambda X: X.astype({c: str for c in cats})
        m = CatBoostClassifier(iterations=10000, early_stopping_rounds=150, **params)
        m.fit(Pool(conv(Xtr), ytr, cat_features=cats, weight=w), eval_set=Pool(conv(Xva), yva, cat_features=cats))
        return (lambda X: m.predict_proba(conv(X))), m.get_best_iteration()
    raise ValueError(model)


def run_cv(ctx, model, params_fn, n_folds=5, seeds=1, balanced=False, keep_raw_highcard=None,
           use_te=True, verbose=True):
    """Out-of-fold + test probabilities averaged over seeds."""
    y, K = ctx["y"], ctx["K"]
    if keep_raw_highcard is None:
        keep_raw_highcard = False  # raw player IDs overfit (CatBoost stopped at ~30 iters); TE is better
    oof = np.zeros((len(y), K))
    pt = np.zeros((len(ctx["Xt"]), K))
    iters, imp = [], None
    cw = len(y) / (K * np.bincount(y, minlength=K))
    for seed in range(seeds):
        folds = make_folds(ctx, n_folds, seed)
        Xs, Xts = build_matrices(ctx, folds, keep_raw_highcard, use_te)
        params = params_fn(seed)
        for f, (ti, vi) in enumerate(folds):
            pred, it = fit_fold(model, params, Xs.iloc[ti], y[ti], Xs.iloc[vi], y[vi],
                                cw[y[ti]] if balanced else None)
            p = pred(Xs.iloc[vi])
            oof[vi] += p / seeds
            pt += pred(Xts) / (n_folds * seeds)
            iters.append(int(it))
            if verbose:
                log(f"{model} seed {seed} fold {f}: iters={it} "
                    f"logloss={log_loss(y[vi], p, labels=range(K)):.4f} "
                    f"macroF1={f1_score(y[vi], p.argmax(1), average='macro'):.4f}")
    return oof, pt, iters


# ----------------------------------------------------------------------------- decision rule

def tune_class_weights(y, proba, n_rounds=4):
    """Coordinate ascent on per-class multipliers: predict argmax(proba * w) to maximise macro-F1."""
    k = proba.shape[1]
    w = np.ones(k)
    best = f1_score(y, proba.argmax(1), average="macro")
    grid = np.exp(np.linspace(np.log(0.1), np.log(10), 61))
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


def write_submission(ctx, test_proba, w, out_dir):
    classes, sample, lab = ctx["classes"], ctx["sample"], ctx["sub_label_col"]
    id_col = ctx["id_col"]
    pred = classes[(test_proba * w).argmax(1)]
    ids = ctx["test"][id_col].values if id_col else np.arange(len(pred))
    sub = pd.DataFrame({id_col or "id": ids, lab: pred})
    if sample is not None:
        key = sample.columns[0]
        sub = sample[[key]].merge(sub.rename(columns={sub.columns[0]: key}), on=key, how="left")
        assert len(sub) == len(sample) and sub[lab].notna().all(), "submission ids don't match sample"
        assert set(sub[lab]) <= set(sample[lab].astype(str)) | set(classes), "unexpected label values"
    path = Path(out_dir) / "submission.csv"
    sub.to_csv(path, index=False)
    log(f"wrote {path}  pred dist:", sub[lab].value_counts(normalize=True).round(3).to_dict())
    return path


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--model", default="lgb", choices=["lgb", "cat", "xgb"])
    ap.add_argument("--target")
    ap.add_argument("--id")
    ap.add_argument("--group", help="column for grouped CV, e.g. match_id; 'none' to disable")
    ap.add_argument("--drop", nargs="*", default=[], help="columns to exclude")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--params", help="JSON file of model params (e.g. from tune.py) to override defaults")
    ap.add_argument("--no-te", action="store_true", help="no target encoding of high-cardinality columns")
    ap.add_argument("--native-highcard", action="store_true", help="also keep raw player columns")
    ap.add_argument("--lookahead", action="store_true", help="use next-ball score deltas (see README)")
    ap.add_argument("--balanced", action="store_true", help="class-balanced sample weights")
    ap.add_argument("--out", default="out")
    ap.add_argument("--name")
    a = ap.parse_args()

    t0 = time.time()
    ctx = prepare(a.data, a.target, a.id, a.group, a.drop, a.lookahead)
    extra = json.load(open(a.params)) if a.params else {}
    params_fn = lambda seed: {**default_params(a.model, ctx["K"], seed, a.lr), **extra}
    oof, pt, iters = run_cv(ctx, a.model, params_fn, a.folds, a.seeds, a.balanced,
                            True if a.native_highcard else None, not a.no_te)

    y, classes = ctx["y"], ctx["classes"]
    f1_argmax = f1_score(y, oof.argmax(1), average="macro")
    w, f1_tuned = tune_class_weights(y, oof)
    ll = log_loss(y, oof)
    log(f"OOF logloss={ll:.4f}  macro-F1 argmax={f1_argmax:.4f}  tuned={f1_tuned:.4f}")
    log("class weights:", dict(zip(classes.tolist(), w.round(2).tolist())))
    print(classification_report(y, (oof * w).argmax(1), target_names=classes, digits=3))

    name = a.name or f"{a.model}_" + time.strftime("%m%d_%H%M%S")
    od = Path(a.out) / name
    od.mkdir(parents=True, exist_ok=True)
    write_submission(ctx, pt, w, od)
    np.save(od / "oof.npy", oof)
    np.save(od / "test_proba.npy", pt)
    json.dump(dict(args=vars(a), classes=classes.tolist(), weights=w.tolist(), logloss=ll,
                   f1_argmax=f1_argmax, f1_tuned=f1_tuned, iters=iters, n_features=len(ctx["feats"]),
                   grouped_cv=ctx["groups"] is not None, minutes=round((time.time() - t0) / 60, 1)),
              open(od / "run.json", "w"), indent=2)
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {od}")


if __name__ == "__main__":
    main()
