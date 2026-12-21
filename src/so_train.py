"""ML Super Over: validate on 2025 (trained on 2022-24), then refit on all seasons and predict 2026.

  python src/so_train.py --name lgb1                    # validation + final submission
  python src/so_train.py --name quick --no-final        # validation only (faster experiments)
  python src/so_train.py --model cat --name cat1
  python src/so_blend.py out/lgb1 out/cat1 --name blend1
Writes out/<name>/: submission.csv, val_proba.npy, test_proba.npy, run.json; appends out/experiments.csv.
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, log_loss

from so_features import CLASSES, add_history, base_features, dyn_features, load, to_model_frame
from train import log, macro_f1_fast, record_experiment, tune_class_weights

K = len(CLASSES)


def test_like_weights(X_val, X_test):
    """Test = one random ball per 2026 match, so its mix of (innings, over, wickets) differs from
    'every ball'. Reweight validation rows so that mix matches test before tuning the decision rule."""
    def cell(X):
        wb = pd.cut(X["wickets"], [-1, 3, 6, 10], labels=False)
        return X["innings"].astype(int).astype(str) + "_" + X["over"].astype(int).astype(str) + "_" + wb.astype(str)
    cv, ct = cell(X_val), cell(X_test)
    ratio = (ct.value_counts(normalize=True) / cv.value_counts(normalize=True)).fillna(1.0)
    w = cv.map(ratio).fillna(1.0).values
    return w / w.mean()


def m3_weights(df):
    """Test sampling (src/exp/sampling.py): uniform match -> uniform innings -> uniform delivery.
    Row weight = 1 / (innings with death overs in the match x balls in that innings), normalised to mean 1."""
    n_inn = df.groupby(["match_id", "innings"])["id"].transform("size")
    n_av = df.groupby("match_id")["innings"].transform("nunique")
    w = 1.0 / (n_av * n_inn)
    return (w / w.mean()).values


def unify_categories(frames):
    cats = [c for c in frames[0].columns if str(frames[0][c].dtype) == "category"]
    for c in cats:
        allv = pd.api.types.union_categoricals([f[c] for f in frames]).categories
        for f in frames:
            f[c] = f[c].cat.set_categories(allv)
    return frames


def params_for(model, seed, lr):
    if model == "lgb":
        return dict(objective="multiclass", num_class=K, learning_rate=lr, num_leaves=63,
                    min_child_samples=200, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1,
                    lambda_l2=10.0, cat_smooth=50, cat_l2=10, min_data_per_group=200, max_cat_to_onehot=8,
                    verbose=-1, seed=seed, num_threads=0, deterministic=True, force_row_wise=True)
    if model == "cat":
        return dict(loss_function="MultiClass", learning_rate=max(lr * 3, 0.08), depth=6, l2_leaf_reg=5,
                    boosting_type="Plain", max_ctr_complexity=1, border_count=128, one_hot_max_size=10,
                    random_seed=seed, thread_count=-1, verbose=0, allow_writing_files=False, used_ram_limit="4gb")
    if model == "lr":
        return dict(C=0.3, max_iter=400)
    if model == "mlp":
        return dict(hidden=(256, 64), alpha=3e-3, lr=1e-3, batch=1024, max_iter=60, seed=seed)
    raise ValueError(model)


def lr_pipeline(X, C, max_iter, head=None):
    """Regularised multinomial logistic regression: log-transformed rates/probabilities, standardised numerics,
    one-hot categoricals (rare levels pooled)."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
    cats = [c for c in X.columns if str(X[c].dtype) == "category"]
    rates = [c for c in X.columns if c.startswith(("s1_", "h_")) and not c.endswith("_n") and c not in cats]
    nums = [c for c in X.columns if c not in cats and c not in rates]
    logit = FunctionTransformer(lambda a: np.log(np.clip(a, 1e-4, 1)), feature_names_out="one-to-one")
    ct = ColumnTransformer([
        ("rate", make_pipeline(SimpleImputer(strategy="median"), logit, StandardScaler()), rates),
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), nums),
        ("cat", make_pipeline(SimpleImputer(strategy="constant", fill_value="NA"),
                              OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)), cats)])
    return make_pipeline(ct, head if head is not None else LogisticRegression(C=C, max_iter=max_iter, tol=1e-4))


def fit_predict(model, params, Xtr, ytr, Xva=None, yva=None, n_iter=None, w=None, wva=None):
    """Early-stop on (Xva, yva) if given, else train exactly n_iter rounds. Returns (predict_fn, iters)."""
    if model == "lgb":
        import lightgbm as lgb
        dtr = lgb.Dataset(Xtr, ytr, weight=w)
        if Xva is not None:
            m = lgb.train(params, dtr, 20000, valid_sets=[lgb.Dataset(Xva, yva, weight=wva, reference=dtr)],
                          callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(500)])
            return (lambda X: m.predict(X, num_iteration=m.best_iteration)), m.best_iteration, m
        m = lgb.train(params, dtr, n_iter)
        return (lambda X: m.predict(X)), n_iter, m
    if model == "cat":
        from catboost import CatBoostClassifier, Pool
        cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
        conv = lambda X: X.astype({c: str for c in cats})
        if Xva is not None:
            m = CatBoostClassifier(iterations=20000, early_stopping_rounds=300, **params)
            m.fit(Pool(conv(Xtr), ytr, cat_features=cats, weight=w),
                  eval_set=Pool(conv(Xva), yva, cat_features=cats, weight=wva))
            return (lambda X: m.predict_proba(conv(X))), m.get_best_iteration() + 1, m
        m = CatBoostClassifier(iterations=n_iter, **params)
        m.fit(Pool(conv(Xtr), ytr, cat_features=cats, weight=w))
        return (lambda X: m.predict_proba(conv(X))), n_iter, m
    if model == "lr":
        conv = lambda X: X.astype({c: str for c in X.columns if str(X[c].dtype) == "category"})
        m = lr_pipeline(Xtr, params["C"], params["max_iter"])
        m.fit(conv(Xtr), ytr, logisticregression__sample_weight=w)
        return (lambda X: m.predict_proba(conv(X))), 1, m
    if model == "mlp":
        # Small MLP on the same preprocessing as the LR; early stopping on an internal 10% split (seeded).
        from sklearn.neural_network import MLPClassifier
        conv = lambda X: X.astype({c: str for c in X.columns if str(X[c].dtype) == "category"})
        head = MLPClassifier(hidden_layer_sizes=params["hidden"], alpha=params["alpha"], batch_size=params["batch"],
                             learning_rate_init=params["lr"], max_iter=params["max_iter"], early_stopping=True,
                             validation_fraction=0.1, n_iter_no_change=5, random_state=params["seed"])
        m = lr_pipeline(Xtr, None, None, head=head)
        m.fit(conv(Xtr), ytr, mlpclassifier__sample_weight=w)
        return (lambda X: m.predict_proba(conv(X))), m[-1].n_iter_, m
    raise ValueError(model)


def season_folds(seasons):
    s = np.asarray(seasons)
    return [(np.where(s != v)[0], np.where(s == v)[0]) for v in sorted(set(s))]


def player_attributes(df, col, players):
    """Numeric attribute matrix for the player in df[col] (for attribute-conditioned priors)."""
    p = players.set_index("player_id").reindex(df[col].values)
    season = pd.to_numeric(df["season"], errors="coerce").values
    A = pd.DataFrame({"sr": p["career_strike_rate"].values, "avg": p["career_bat_avg"].values,
                      "econ": p["career_economy"].values, "bsr": p["career_bowl_sr"].values,
                      "age": season - p["born"].values, "exp": season - p["debut_season"].values}, index=df.index)
    A = A.fillna(A.median())
    for c in ["role", "bat_hand", "bowl_style"]:
        A = A.join(pd.get_dummies(p[c].astype(str).values, prefix=c).set_index(df.index).astype(float))
    A = A.join(pd.get_dummies(df["league"].astype(str), prefix="lg").astype(float))
    return A


def attribute_prior(A_src, R_src, key_src, A_app, alpha, lam=10.0):
    """Ridge from player attributes to the player's mean residual (player-level, weighted by n/(n+alpha)).
    Returns the predicted residual vector for every apply row."""
    from sklearn.linear_model import Ridge
    d = pd.DataFrame(R_src); d["k"] = key_src.values
    g = d.groupby("k"); m = g.mean(); n = g.size()
    Ap = A_src.groupby(key_src.values).first().reindex(m.index)
    cols = sorted(set(A_src.columns) | set(A_app.columns))
    Ap = Ap.reindex(columns=cols, fill_value=0.0); Aa = A_app.reindex(columns=cols, fill_value=0.0)
    mu, sd = Ap.mean(), Ap.std().replace(0, 1)
    r = Ridge(alpha=lam).fit((Ap - mu) / sd, m.values, sample_weight=(n / (n + alpha)).values)
    return r.predict((Aa - mu) / sd)


def residual_history(Xb_fit, df_fit, y_fit, Xb_apply, df_apply, folds, alpha=50, keys=None, deterministic=False,
                     nested=False, players=None, s1=None, decay=None):
    """Two-stage player effects. Stage 1: a situation-only model (no player history) gives each row an
    expected outcome mix, out-of-season. Stage 2: per player/matchup, the smoothed mean of (actual - expected),
    from other seasons for fit rows and from all fit rows for apply rows. Separates 'who' from 'when'."""
    import lightgbm as lgb
    from so_features import history_keys
    P = np.zeros((len(y_fit), K))
    Pa = [np.zeros((len(x), K)) for x in Xb_apply]
    prm = dict(objective="multiclass", num_class=K, learning_rate=0.08, num_leaves=63, min_child_samples=200,
               feature_fraction=0.6, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=0,
               seed=0)
    if deterministic:
        prm.update(deterministic=True, force_row_wise=True)
    s1 = s1 or {}
    rounds = int(s1.pop("rounds", 250)) if s1 else 250
    prm.update(s1)
    for fi, vi in folds:
        m = lgb.train(prm, lgb.Dataset(Xb_fit.iloc[fi], y_fit[fi]), rounds)
        P[vi] = m.predict(Xb_fit.iloc[vi])
        for j, x in enumerate(Xb_apply):
            Pa[j] += m.predict(x) / len(folds)
    R = np.eye(K)[y_fit] - P
    kf = history_keys(df_fit, Xb_fit)
    ka = [history_keys(d, x) for d, x in zip(df_apply, Xb_apply)]
    names = keys or ["bat", "bowl", "ns", "bat_btype", "bowl_hand", "bowl_plan", "bowl_after", "bat_bowl"]

    from so_features import season_decay
    sf = df_fit["season"].values

    def enc(kfit, Rfit, kapp, wts=None):
        wts = np.ones(len(Rfit)) if wts is None else wts
        d = pd.DataFrame(Rfit * wts[:, None])
        d["k"] = kfit.values
        g = d.groupby("k")
        cnt = pd.Series(wts).groupby(kfit.values).sum().reindex(g.sum().index)
        tab = g.sum() / (cnt.values[:, None] + alpha)
        return np.nan_to_num(tab.reindex(kapp.values).values)

    # Nested cross-fitting: R of the *source* rows used to encode receiving fold v must come from stage-1 models
    # that never saw fold v either. Otherwise row i's label reaches its own feature through the stage-1 fit.
    Rn = {}
    if nested:
        assert len(folds) >= 3, "--nested-resid needs at least 3 fit seasons"
        for a_i, (fa, va) in enumerate(folds):
            Rv = np.zeros((len(y_fit), K))
            for b_i, (fb, vb) in enumerate(folds):
                if b_i == a_i:
                    continue
                src = np.setdiff1d(fb, va)          # rows in neither the receiving fold nor the predicted fold
                mb = lgb.train(prm, lgb.Dataset(Xb_fit.iloc[src], y_fit[src]), rounds)
                Rv[vb] = np.eye(K)[y_fit[vb]] - mb.predict(Xb_fit.iloc[vb])
            Rn[a_i] = Rv

    out_fit, out_app = {}, [dict() for _ in Xb_apply]
    # attribute-conditioned priors for player keys (--cold-prior): smoothing target = predicted residual, not 0.
    # Fit rows: prior model fitted on the source (other-season) rows only. Adds rc_* (encoding) and cp_* (prior).
    pcol = {"bat": "batter_id", "ns": "non_striker_id", "bowl": "bowler_id"}
    if players is not None:
        Rsrc = (lambda f_i: Rn[f_i]) if nested else (lambda f_i: R)
        for nm, col in pcol.items():
            Af, Aa = player_attributes(df_fit, col, players), [player_attributes(d, col, players) for d in df_apply]
            e, cp = np.zeros((len(y_fit), K)), np.zeros((len(y_fit), K))
            for f_i, (fi, vi) in enumerate(folds):
                Rs = Rsrc(f_i)
                pri = attribute_prior(Af.iloc[fi], Rs[fi], kf[nm].iloc[fi], Af.iloc[vi], alpha)
                d = pd.DataFrame(Rs[fi]); d["k"] = kf[nm].iloc[fi].values; g = d.groupby("k")
                kv = kf[nm].iloc[vi].values
                sm = g.sum().reindex(kv).fillna(0).values; n = g.size().reindex(kv).fillna(0).values
                e[vi] = (sm + alpha * pri) / (n[:, None] + alpha); cp[vi] = pri
            for k, c in enumerate(CLASSES):
                out_fit[f"rc_{nm}_{c}"], out_fit[f"cp_{nm}_{c}"] = e[:, k], cp[:, k]
            d = pd.DataFrame(R); d["k"] = kf[nm].values; g = d.groupby("k")
            for j in range(len(Xb_apply)):
                pri = attribute_prior(Af, R, kf[nm], Aa[j], alpha)
                kv = ka[j][nm].values
                sm = g.sum().reindex(kv).fillna(0).values; n = g.size().reindex(kv).fillna(0).values
                ea = (sm + alpha * pri) / (n[:, None] + alpha)
                for k, c in enumerate(CLASSES):
                    out_app[j][f"rc_{nm}_{c}"], out_app[j][f"cp_{nm}_{c}"] = ea[:, k], pri[:, k]
    for nm in names:
        e = np.zeros((len(y_fit), K))
        for f_i, (fi, vi) in enumerate(folds):
            e[vi] = enc(kf[nm].iloc[fi], (Rn[f_i] if nested else R)[fi], kf[nm].iloc[vi],
                        season_decay(sf[fi], sf[vi][0], decay))
        for k, c in enumerate(CLASSES):
            out_fit[f"r_{nm}_{c}"] = e[:, k]
        for j in range(len(Xb_apply)):
            ea = enc(kf[nm], R, ka[j][nm], season_decay(sf, df_apply[j]["season"].values[0], decay))
            for k, c in enumerate(CLASSES):
                out_app[j][f"r_{nm}_{c}"] = ea[:, k]
    stage1 = {f"s1_{c}": P[:, k] for k, c in enumerate(CLASSES)}
    out_fit.update(stage1)
    for j in range(len(Xb_apply)):
        out_app[j].update({f"s1_{c}": Pa[j][:, k] for k, c in enumerate(CLASSES)})
    return pd.DataFrame(out_fit), [pd.DataFrame(o) for o in out_app]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--model", default="lgb", choices=["lgb", "cat", "lr", "mlp"])
    ap.add_argument("--name")
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--alpha", type=float, default=30, help="smoothing for player history rates")
    ap.add_argument("--hist", nargs="*", default=None, help="history keys to use (default: all)")
    ap.add_argument("--hist-add", nargs="*", default=[], help="opt-in history keys added to the default set "
                    "(team, team_btype, bat_after); also used for --resid-hist")
    ap.add_argument("--drop", nargs="*", default=[], help="feature columns to drop")
    ap.add_argument("--valid-season", type=int, default=2025)
    ap.add_argument("--no-final", action="store_true", help="skip the refit on all seasons / test prediction")
    ap.add_argument("--iter-scale", type=float, default=1.15, help="final rounds = best_iter x this")
    ap.add_argument("--resid-hist", action="store_true", help="add two-stage residual player effects")
    ap.add_argument("--params", default="{}", help='JSON overrides, e.g. \'{"num_leaves": 127}\'')
    ap.add_argument("--out", default="out")
    # research-programme options (all opt-in; defaults reproduce the original recipe exactly)
    ap.add_argument("--train-weight", choices=["none", "m3"], default="none", help="sample weights for training")
    ap.add_argument("--eval-weight", choices=["cell", "m3"], default="cell",
                    help="weights for validation log loss, early stopping (m3 only) and the decision rule")
    ap.add_argument("--max-season", type=int, default=None, help="drop seasons after this (chronological validation)")
    ap.add_argument("--nested-resid", action="store_true", help="fully nested cross-fitting in residual_history")
    ap.add_argument("--decay", type=float, default=None, help="time decay of history by season lag, e.g. 0.7")
    ap.add_argument("--s1-params", default="{}", help='stage-1 overrides incl. "rounds", e.g. \'{"rounds":500,"learning_rate":0.05}\'')
    ap.add_argument("--cold-prior", action="store_true",
                    help="attribute-conditioned residual priors for players (needs --resid-hist)")
    ap.add_argument("--dyn", action="store_true", help="add game-dynamics features (so_features.dyn_features)")
    ap.add_argument("--stage1-deterministic", action="store_true", help="deterministic stage-1 LightGBM")
    a = ap.parse_args()
    from so_features import OPTIONAL_KEYS
    RESID_DEFAULT = ["bat", "bowl", "ns", "bat_btype", "bowl_hand", "bowl_plan", "bowl_after", "bat_bowl"]
    rkeys = None
    if a.hist_add:
        bad = set(a.hist_add) - OPTIONAL_KEYS
        assert not bad, f"unknown --hist-add keys {bad}"
        base = a.hist or ["bat", "bowl", "ns", "bat_btype", "bowl_hand", "bowl_plan", "bat_bowl", "venue",
                          "bowl_after"]
        a.hist = base + list(a.hist_add)
        rkeys = RESID_DEFAULT + list(a.hist_add)
    extra = json.loads(a.params)
    t0 = time.time()
    name = a.name or f"so_{a.model}_" + time.strftime("%m%d_%H%M%S")
    od = Path(a.out) / name
    od.mkdir(parents=True, exist_ok=True)

    train, test, players, venues = load(a.data)
    if a.max_season is not None:
        train = train[train["season"] <= a.max_season].reset_index(drop=True)
    y = pd.Categorical(train["label"], categories=CLASSES).codes.astype(int)
    assert (y >= 0).all(), "unexpected label values"
    Xall = base_features(train, players, venues)
    Xte = base_features(test, players, venues)
    if a.dyn:
        Xall = pd.concat([Xall, dyn_features(train, Xall)], axis=1)
        Xte = pd.concat([Xte, dyn_features(test, Xte)], axis=1)
    log(f"base features: {Xall.shape[1]}")

    # ---------------- validation: fit 2022-24, evaluate 2025
    va = (train["season"] == a.valid_season).values
    fit_df, val_df = train[~va].reset_index(drop=True), train[va].reset_index(drop=True)
    Xf, Xv = Xall[~va].reset_index(drop=True), Xall[va].reset_index(drop=True)
    yf, yv = y[~va], y[va]
    if a.resid_hist:
        bf, bv = unify_categories([to_model_frame(Xf), to_model_frame(Xv)])
        rf, (rv,) = residual_history(bf, fit_df, yf, [bv], [val_df], season_folds(fit_df["season"]), keys=rkeys,
                                       deterministic=a.stage1_deterministic, nested=a.nested_resid,
                                       players=players if a.cold_prior else None,
                                       s1=json.loads(a.s1_params), decay=a.decay)
        log(f"residual history: {rf.shape[1]} features")
    Xf, (Xv,) = add_history(Xf, fit_df, yf, [Xv], [val_df], season_folds(fit_df["season"]), a.alpha, a.hist,
                            decay=a.decay)
    if a.resid_hist:
        Xf, Xv = pd.concat([Xf, rf], axis=1), pd.concat([Xv, rv], axis=1)
    drop = [c for c in a.drop if c in Xf.columns]
    Xf, Xv = Xf.drop(columns=drop), Xv.drop(columns=drop)
    Xf, Xv = unify_categories([to_model_frame(Xf), to_model_frame(Xv)])
    log(f"validation: fit {Xf.shape}, valid {Xv.shape}, {len(Xf.columns)} features")

    wv = m3_weights(val_df) if a.eval_weight == "m3" else test_like_weights(Xall[va].reset_index(drop=True), Xte)
    wf = m3_weights(fit_df) if a.train_weight == "m3" else None
    wes = wv if a.eval_weight == "m3" else None
    np.save(od / "val_ids.npy", val_df["id"].values.astype(str))
    pv = np.zeros((len(yv), K))
    iters = []
    for seed in range(a.seeds):
        pred, it, m = fit_predict(a.model, {**params_for(a.model, seed, a.lr), **extra}, Xf, yf, Xv, yv, w=wf, wva=wes)
        pv += pred(Xv) / a.seeds
        iters.append(int(it))
        log(f"seed {seed}: best iter {it}")
    ll = log_loss(yv, pv, sample_weight=wv)
    f1_arg = macro_f1_fast(yv, pv.argmax(1), K, wv)
    cw, f1_t = tune_class_weights(yv, pv, n_bags=12, sample_weight=wv)
    f1_t_plain = macro_f1_fast(yv, (pv * cw).argmax(1), K)
    log(f"VALID {a.valid_season}: logloss={ll:.4f}  macroF1 argmax={f1_arg:.4f}  tuned={f1_t:.4f} "
        f"(unweighted {f1_t_plain:.4f})")
    log("class weights: " + str(dict(zip(CLASSES, cw.round(2).tolist()))))
    rep = pd.Series(f1_score(yv, (pv * cw).argmax(1), average=None, sample_weight=wv), index=CLASSES).round(3)
    log("per-class F1: " + str(rep.to_dict()))
    if a.model == "lgb":
        imp = pd.Series(m.feature_importance("gain"), index=Xf.columns).sort_values(ascending=False)
        imp.to_csv(od / "importance.csv")
        log("top features: " + ", ".join(imp.index[:25]))
    np.save(od / "val_proba.npy", pv)
    np.save(od / "val_weights.npy", wv)

    meta = dict(args=vars(a), classes=CLASSES, class_weights=cw.tolist(), valid_logloss=ll, valid_f1_argmax=f1_arg,
                valid_f1_tuned=f1_t, iters=iters, n_features=len(Xf.columns),
                git_commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                                          text=True).stdout.strip())

    # ---------------- final: fit all seasons, predict 2026
    if not a.no_final:
        if a.resid_hist:
            ba, bt = unify_categories([to_model_frame(Xall.copy()), to_model_frame(Xte.copy())])
            ra, (rt,) = residual_history(ba, train, y, [bt], [test], season_folds(train["season"]), keys=rkeys,
                                           deterministic=a.stage1_deterministic, nested=a.nested_resid,
                                           players=players if a.cold_prior else None,
                                           s1=json.loads(a.s1_params), decay=a.decay)
        Xa, (Xt,) = add_history(Xall.copy(), train, y, [Xte.copy()], [test], season_folds(train["season"]),
                                a.alpha, a.hist, decay=a.decay)
        if a.resid_hist:
            Xa, Xt = pd.concat([Xa, ra], axis=1), pd.concat([Xt, rt], axis=1)
        Xa, Xt = Xa.drop(columns=drop), Xt.drop(columns=drop)
        Xa, Xt = unify_categories([to_model_frame(Xa), to_model_frame(Xt)])
        n_final = int(np.mean(iters) * a.iter_scale)
        pt = np.zeros((len(Xt), K))
        for seed in range(a.seeds):
            pred, _, _ = fit_predict(a.model, {**params_for(a.model, seed, a.lr), **extra}, Xa, y, n_iter=n_final,
                                     w=m3_weights(train) if a.train_weight == "m3" else None)
            pt += pred(Xt) / a.seeds
        log(f"final: refit on {len(Xa)} rows for {n_final} rounds")
        np.save(od / "test_proba.npy", pt)
        sub = pd.DataFrame({"id": test["id"], "label": np.array(CLASSES)[(pt * cw).argmax(1)]})
        sub.to_csv(od / "submission.csv", index=False)
        log("test prediction mix: " + str(sub["label"].value_counts(normalize=True).round(3).to_dict()))
        meta["final_rounds"] = n_final
    json.dump(meta, open(od / "run.json", "w"), indent=2)
    settings = " ".join(f"--{k}={v}" for k, v in vars(a).items()
                        if v not in (None, False, []) and k not in ("data", "out", "name", "model"))
    record_experiment(a.out, name, a.model, f1_t, ll, settings)
    log(f"done in {(time.time() - t0) / 60:.1f} min -> {od}")


if __name__ == "__main__":
    main()
