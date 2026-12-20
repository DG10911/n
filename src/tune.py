"""Optuna search for LightGBM/XGBoost/CatBoost params, scored by OOF log loss on 3 folds.

Usage: python src/tune.py --data data/real --model lgb --minutes 30
Writes out/params_<model>.json, then: python src/train.py --model lgb --params out/params_lgb.json
Log loss (not macro-F1) is the objective: it is smooth and the class-weight step turns good
probabilities into good macro-F1 afterwards.
"""
import argparse
import json
from pathlib import Path

import optuna
from sklearn.metrics import f1_score, log_loss

from train import default_params, log, prepare, run_cv


# train.py defaults, enqueued as trial 0 so every search starts from the known baseline
BASELINE = {
    "lgb": dict(num_leaves=63, min_child_samples=40, feature_fraction=0.7, bagging_fraction=0.8,
                lambda_l1=1e-3, lambda_l2=1.0, min_split_gain=0.0, cat_smooth=20.0),
    "xgb": dict(max_depth=6, min_child_weight=5.0, subsample=0.8, colsample_bytree=0.7,
                reg_lambda=1.0, reg_alpha=1e-3, gamma=0.0),
    "cat": dict(depth=6, l2_leaf_reg=3.0, random_strength=1.0, bagging_temperature=1.0),
}


def space(trial, model):
    if model == "lgb":
        return dict(num_leaves=trial.suggest_int("num_leaves", 15, 255, log=True),
                    min_child_samples=trial.suggest_int("min_child_samples", 10, 300, log=True),
                    feature_fraction=trial.suggest_float("feature_fraction", 0.3, 1.0),
                    bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
                    lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 10, log=True),
                    lambda_l2=trial.suggest_float("lambda_l2", 1e-3, 30, log=True),
                    min_split_gain=trial.suggest_float("min_split_gain", 0, 0.5),
                    cat_smooth=trial.suggest_float("cat_smooth", 1, 100, log=True))
    if model == "xgb":
        return dict(max_depth=trial.suggest_int("max_depth", 3, 10),
                    min_child_weight=trial.suggest_float("min_child_weight", 1, 100, log=True),
                    subsample=trial.suggest_float("subsample", 0.5, 1.0),
                    colsample_bytree=trial.suggest_float("colsample_bytree", 0.3, 1.0),
                    reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 30, log=True),
                    reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
                    gamma=trial.suggest_float("gamma", 0, 1))
    if model == "cat":
        return dict(depth=trial.suggest_int("depth", 4, 9),
                    l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 0.5, 30, log=True),
                    random_strength=trial.suggest_float("random_strength", 0.1, 10, log=True),
                    bagging_temperature=trial.suggest_float("bagging_temperature", 0, 2))
    raise ValueError(model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--model", default="lgb", choices=["lgb", "xgb", "cat"])
    ap.add_argument("--target")
    ap.add_argument("--group")
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--lr", type=float, default=0.08, help="higher lr while searching, for speed")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()

    ctx = prepare(a.data, a.target, None, a.group, a.drop)

    def objective(trial):
        p = space(trial, a.model)
        oof, _, it = run_cv(ctx, a.model, lambda s: {**default_params(a.model, ctx["K"], s, a.lr), **p},
                            n_folds=3, verbose=False)
        ll = log_loss(ctx["y"], oof)
        f1 = f1_score(ctx["y"], oof.argmax(1), average="macro")
        log(f"trial {trial.number}: logloss={ll:.4f} f1_argmax={f1:.4f} iters={it} {p}")
        return ll

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
    study.enqueue_trial(BASELINE[a.model])
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, timeout=a.minutes * 60, catch=(Exception,))
    best = study.best_params
    log(f"best logloss={study.best_value:.4f} after {len(study.trials)} trials: {best}")
    path = Path(a.out) / f"params_{a.model}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(best, open(path, "w"), indent=2)
    log(f"saved {path}. Full run: python src/train.py --model {a.model} --params {path} --lr 0.03")


if __name__ == "__main__":
    main()
