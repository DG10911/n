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


def prepare(data_dir, target=None, id_col=None, group=None, drop=(), lookahead=False, rescale=()):
    """Load files, build features, return everything the models need in a dict."""
    d = Path(data_dir)
    tr_p, te_p, ss_p = find_file(d, "train"), find_file(d, "test"), find_file(d, "sample", "submission")
    log(f"files: train={tr_p} test={te_p} sample={ss_p}")
    train, test = read(tr_p), read(te_p)
    sample = read(ss_p) if ss_p else None
    log(f"train {train.shape}  test {test.shape}")
    for spec in rescale or ():
        col, f = spec.split("=")
        test[col] = test[col] / float(f)
        log(f"rescaled test['{col}'] /= {f}  (undoing a train->test scaling found by eda.py)")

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
    # player/ID-like columns stored as integers must be categories, not quantities
    for col in full.columns:
        is_player = col in {cols.get("batter"), cols.get("bowler")}
        idlike = (col.lower().endswith("_id") or col.lower().endswith("id")) and col not in {id_col, cols.get("match")}
        if (is_player or idlike) and pd.api.types.is_numeric_dtype(full[col]) and full[col].nunique() > 30:
            full[col] = full[col].astype(str)
            log(f"treating integer column '{col}' as categorical")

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
    if model == "lr":
        return dict(alpha=3.0, max_iter=1000, tol=1e-3)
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
    if model == "lr":
        # Multinomial logistic regression on one-hot categoricals + spline-expanded numerics. If the
        # simulator draws each ball from softmax(additive logits) this is the well-specified model.
        from sklearn.compose import ColumnTransformer
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler
        cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
        nums = [c for c in Xtr.columns if c not in cats]

        def conv(X):
            X = X.astype({c: str for c in cats})
            X[nums] = X[nums].astype(float).replace([np.inf, -np.inf], np.nan)
            return X
        pre = ColumnTransformer([
            ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False), cats),
            ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                                SplineTransformer(n_knots=5, knots="quantile")), nums)])
        m = make_pipeline(pre, LogisticRegression(alpha=params["alpha"], max_iter=params["max_iter"], tol=params["tol"]))
        m.fit(conv(Xtr), ytr, logisticregression__sample_weight=w)
        return (lambda X: m.predict_proba(conv(X))), m[-1].n_iter_[0]
    raise ValueError(model)


def run_cv(ctx, model, params_fn, n_folds=5, seeds=1, balanced=False, keep_raw_highcard=None,
           use_te=True, verbose=True, sample_weight=None):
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
            w = np.ones(len(ti))
            if balanced:
                w = w * cw[y[ti]]
            if sample_weight is not None:
                w = w * sample_weight[ti]
            keep = w > 0
            pred, it = fit_fold(model, params, Xs.iloc[ti[keep]], y[ti[keep]], Xs.iloc[vi], y[vi],
                                None if np.allclose(w, 1) else w[keep])
            p = pred(Xs.iloc[vi])
            oof[vi] += p / seeds
            pt += pred(Xts) / (n_folds * seeds)
            iters.append(int(it))
            if verbose:
                log(f"{model} seed {seed} fold {f}: iters={it} "
                    f"logloss={log_loss(y[vi], p, labels=range(K)):.4f} "
                    f"macroF1={f1_score(y[vi], p.argmax(1), average='macro'):.4f}")
    return oof, pt, iters


def noise_mask(y, oof, frac):
    """Confident-learning style: flag rows whose given label looks wrong. Returns bool mask of suspects.
    A row is a suspect if its label's OOF prob is below that class's average self-confidence and
    another class is predicted; the `frac` most confident disagreements are flagged."""
    n = len(y)
    self_p = oof[np.arange(n), y]
    thr = np.array([self_p[y == k].mean() for k in range(oof.shape[1])])
    margin = oof.max(1) - self_p
    cand = (self_p < thr[y]) & (oof.argmax(1) != y)
    order = np.argsort(-margin * cand)
    mask = np.zeros(n, bool)
    mask[order[: min(int(frac * n), cand.sum())]] = True
    return mask


def adversarial_weights(ctx, clip=10.0):
    """Density-ratio weights p(test|x)/p(train|x) from a train-vs-test classifier (OOF for train rows)."""
    import lightgbm as lgb
    feats = [c for c in ctx["feats"] if not c.startswith("f_freq_") and c not in ctx["high_card"]]
    X = pd.concat([ctx["X"][feats], ctx["Xt"][feats]], ignore_index=True)
    z = np.r_[np.zeros(len(ctx["X"])), np.ones(len(ctx["Xt"]))]
    p = np.zeros(len(z))
    for ti, vi in StratifiedKFold(5, shuffle=True, random_state=0).split(X, z):
        m = lgb.train(dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=100,
                           verbose=-1), lgb.Dataset(X.iloc[ti], z[ti]), 300)
        p[vi] = m.predict(X.iloc[vi])
    pt = np.clip(p[: len(ctx["X"])], 1e-4, 1 - 1e-4)
    w = pt / (1 - pt) * (len(ctx["X"]) / len(ctx["Xt"]))
    w = np.clip(w / w.mean(), 1 / clip, clip)
    from sklearn.metrics import roc_auc_score
    ess = w.sum() ** 2 / (w ** 2).sum() / len(w)
    log(f"adversarial AUC={roc_auc_score(z, p):.3f}; train weights: median {np.median(w):.2f}, "
        f"p95 {np.quantile(w, .95):.2f}, effective sample {ess:.0%}")
    if ess < 0.4:
        # Tested on simulated data: with a mis-scaled column (AUC 0.97, ESS 12%) weighting dropped
        # held-out macro-F1 from 0.263 to 0.235. Fix the drifting column (--rescale / --drop) first.
        log("!! shift too strong for importance weighting: IGNORING --adv-weight. Run eda.py, fix the "
            "drifting columns with --rescale or --drop, then retry.")
        return np.ones(len(w))
    return w / w.mean()


# ----------------------------------------------------------------------------- decision rule

def macro_f1_fast(y, pred, K, sample_weight=None):
    """Same value as sklearn f1_score(average='macro') when all K labels occur in y; ~25x faster."""
    cm = np.bincount(y * K + pred, weights=sample_weight, minlength=K * K).reshape(K, K)
    tp = np.diag(cm)
    denom = cm.sum(0) + cm.sum(1)
    return float(np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1e-12), 0.0)))


GRID = np.exp(np.linspace(np.log(0.1), np.log(10), 61))


def _tune_once(y, proba, K, sample_weight=None, n_rounds=4):
    """Coordinate ascent in log space. When only class c's weight changes, the prediction is either c or
    the best of the other classes (fixed), so each grid point costs one comparison + one bincount."""
    lp = np.log(np.clip(proba, 1e-12, 1))
    lw = np.zeros(K)
    lg = np.log(GRID)
    best = macro_f1_fast(y, lp.argmax(1), K, sample_weight)
    for _ in range(n_rounds):
        improved = False
        for c in range(K):
            other = lp + lw
            other[:, c] = -np.inf
            arg_o, max_o = other.argmax(1), other.max(1)
            for g in lg:
                pred = np.where(lp[:, c] + g > max_o, c, arg_o)
                s = macro_f1_fast(y, pred, K, sample_weight)
                if s > best + 1e-9:
                    best, lw[c], improved = s, g, True
        if not improved:
            break
    w = np.exp(lw)
    return w / w.mean()


def tune_class_weights(y, proba, n_bags=12, sample_weight=None, seed=0):
    """Per-class multipliers for argmax(proba * w) maximising macro-F1 (= additive log-prob offsets).
    Averaged in log space over bootstrap resamples: same bias, lower variance (+0.001 on held-out sim data)."""
    K = proba.shape[1]
    if n_bags <= 1:
        w = _tune_once(y, proba, K, sample_weight)
    else:
        rng = np.random.default_rng(seed)
        logs = []
        for _ in range(n_bags):
            i = rng.integers(0, len(y), len(y))
            logs.append(np.log(_tune_once(y[i], proba[i], K, None if sample_weight is None else sample_weight[i])))
        w = np.exp(np.mean(logs, 0))
        w /= w.mean()
    return w, macro_f1_fast(y, (proba * w).argmax(1), K, sample_weight)


def record_experiment(out_root, name, model, f1_tuned, logloss, extra=""):
    """Append one line per run to out/experiments.csv: the day's scoreboard of what helped."""
    path = Path(out_root) / "experiments.csv"
    new = not path.exists()
    import csv
    with open(path, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["time", "name", "model", "oof_f1_tuned", "oof_logloss", "settings"])
        wr.writerow([time.strftime("%H:%M"), name, model, f"{f1_tuned:.4f}", f"{logloss:.4f}", extra])
    rows = pd.read_csv(path, on_bad_lines="skip").sort_values("oof_f1_tuned", ascending=False)
    log("best runs so far:\n" + rows.head(5).to_string(index=False))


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
    ap.add_argument("--model", default="lgb", choices=["lgb", "cat", "xgb", "lr"])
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
    ap.add_argument("--rescale", nargs="*", default=[], metavar="COL=FACTOR",
                    help="divide test COL by FACTOR (e.g. ball_speed=0.851 from eda.py's drift report)")
    ap.add_argument("--prune-noise", type=float, default=0.0, metavar="FRAC",
                    help="zero-weight the FRAC of train rows most likely mislabelled (2-pass)")
    ap.add_argument("--adv-weight", action="store_true", help="weight train rows by how test-like they are")
    ap.add_argument("--out", default="out")
    ap.add_argument("--name")
    a = ap.parse_args()

    t0 = time.time()
    ctx = prepare(a.data, a.target, a.id, a.group, a.drop, a.lookahead, a.rescale)
    extra = json.load(open(a.params)) if a.params else {}
    params_fn = lambda seed: {**default_params(a.model, ctx["K"], seed, a.lr), **extra}
    sw = adversarial_weights(ctx) if a.adv_weight else None
    if a.prune_noise > 0:
        log(f"noise pruning pass 1: fitting to find suspect labels")
        oof0, _, _ = run_cv(ctx, a.model, params_fn, a.folds, 1, a.balanced,
                            True if a.native_highcard else None, not a.no_te, verbose=False, sample_weight=sw)
        sus = noise_mask(ctx["y"], oof0, a.prune_noise)
        log(f"flagged {sus.mean():.1%} of train rows as likely mislabelled; by class: "
            + str(dict(zip(ctx["classes"].tolist(), np.bincount(ctx["y"][sus], minlength=ctx["K"]).tolist()))))
        sw = (np.ones(len(ctx["y"])) if sw is None else sw) * (~sus)
    oof, pt, iters = run_cv(ctx, a.model, params_fn, a.folds, a.seeds, a.balanced,
                            True if a.native_highcard else None, not a.no_te, sample_weight=sw)

    y, classes = ctx["y"], ctx["classes"]
    f1_argmax = f1_score(y, oof.argmax(1), average="macro")
    w, f1_tuned = tune_class_weights(y, oof)
    ll = log_loss(y, oof)
    log(f"OOF logloss={ll:.4f}  macro-F1 argmax={f1_argmax:.4f}  tuned={f1_tuned:.4f}")
    if a.adv_weight and sw is not None:
        top = sw >= np.quantile(sw, 0.7)
        log(f"OOF macro-F1 on the 30% most test-like train rows: {f1_score(y[top], (oof[top] * w).argmax(1), average='macro'):.4f}")
    log("class weights:", dict(zip(classes.tolist(), w.round(2).tolist())))
    print(classification_report(y, (oof * w).argmax(1), target_names=classes, digits=3))

    name = a.name or f"{a.model}_" + time.strftime("%m%d_%H%M%S")
    od = Path(a.out) / name
    od.mkdir(parents=True, exist_ok=True)
    write_submission(ctx, pt, w, od)
    np.save(od / "oof.npy", oof)
    np.save(od / "test_proba.npy", pt)
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    json.dump(dict(args=vars(a), git_commit=commit, classes=classes.tolist(), weights=w.tolist(), logloss=ll,
                   f1_argmax=f1_argmax, f1_tuned=f1_tuned, iters=iters, n_features=len(ctx["feats"]),
                   grouped_cv=ctx["groups"] is not None, minutes=round((time.time() - t0) / 60, 1)),
              open(od / "run.json", "w"), indent=2)
    settings = " ".join(f"--{k}={v}" for k, v in vars(a).items()
                        if v not in (None, False, []) and k not in ("data", "out", "name", "model"))
    record_experiment(a.out, name, a.model, f1_tuned, ll, settings)
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {od}")


if __name__ == "__main__":
    main()
