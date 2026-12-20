"""Shared helpers for src/exp experiments."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from so_features import CLASSES
from train import macro_f1_fast, tune_class_weights, _tune_once

K = 7
ROOT = Path(__file__).resolve().parents[2]
D, OUT = ROOT / "data/real", ROOT / "out"


def m3_weights(df):
    """Test sampling = uniform match -> uniform innings -> uniform delivery: weight = 1/(innings in match * balls in innings)."""
    n_inn = df.groupby(["match_id", "innings"]).id.transform("size")
    n_av = df.groupby("match_id").innings.transform("nunique")
    w = 1.0 / (n_av * n_inn)
    return (w / w.mean()).values


def season_frame(season):
    tr = pd.read_csv(D / "train.csv", usecols=["id", "match_id", "season", "innings", "label", "batter_id", "bowler_id"])
    v = tr[tr.season == season].reset_index(drop=True)
    y = pd.Categorical(v.label, categories=CLASSES).codes.astype(int)
    return tr, v, y


def match_splits(match_ids, n_rep=5, seed=0):
    """Yield (A, B) boolean masks: random 50/50 split of matches, both directions."""
    rng = np.random.default_rng(seed); u = np.unique(match_ids)
    for _ in range(n_rep):
        A = np.isin(match_ids, rng.choice(u, len(u) // 2, replace=False))
        yield A, ~A
        yield ~A, A


def paired_boot(y, pa, pb, w, groups, n=500, seed=0):
    """Match-level paired bootstrap of macro-F1(pa) - macro-F1(pb). Returns mean, 2.5%, 97.5%."""
    rng = np.random.default_rng(seed); u, inv = np.unique(groups, return_inverse=True)
    idx_by = pd.Series(np.arange(len(y))).groupby(inv).apply(np.array).values
    d = []
    for _ in range(n):
        pick = np.concatenate(idx_by[rng.integers(0, len(u), len(u))])
        d.append(macro_f1_fast(y[pick], pa[pick], K, w[pick]) - macro_f1_fast(y[pick], pb[pick], K, w[pick]))
    d = np.array(d); return d.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5)
