"""Same-season RESIDUAL player effects from balls reconstructed out of this_over / prev_ball (opt-in research).

Every row's this_over lists the earlier balls of the current over: all bowled by the row's bowler, and (walking back
from the current striker with the strike rules: 1/3 swap ends, W stops the walk) faced by a known batter. For each
attributed ball the residual (one-hot outcome - expected mix) is accumulated per player within the season. The
expected mix is the row's stage-1 situation-only probability s1_* (an approximation for the earlier balls of the
same over: same bowler, same over, nearly the same match state). This is the same-season analogue of --resid-hist.

Training/validation seasons (have match_id): 5-fold cross-fitting by match, rows get aggregates from OTHER folds only,
so a row's value cannot depend on its own match. Test (2026, one pre-ball row per match): all other rows.
Weights: 1 per attributed ball occurrence. Smoothing: sum / (n + ALPHA).
"""
import os
import zlib

import numpy as np
import pandas as pd

CLASSES = ["dot", "double", "extra", "four", "single", "six", "wicket"]
TOK2C = {".": 0, "2": 1, "3": 1, "wd": 2, "4": 3, "1": 4, "6": 5, "W": 6}
ALPHA = 30.0
K_FOLDS = 5
# RX_DEDUP=1 (opt-in, off by default): on seasons with every death ball as a row (train/valid), take only the LAST
# token of each row's this_over, so every earlier ball is counted exactly once (as it is in test, one row per match).
# Default (off) counts a ball once per later row of the same over (~2.5x duplication relative to test).
DEDUP = os.environ.get("RX_DEDUP", "0") == "1"


def _records(df, S, dedup=False):
    """Long records (key_type, player, row, class, expected 7-vector) for attributed earlier balls.
    dedup: use only the last token of each this_over (each ball once when every delivery is a row)."""
    bat_rows, bat_keys, bat_cls = [], [], []
    bowl_rows, bowl_cls = [], []
    seqs = df["this_over"].fillna("").str.split().values
    pbs = df["prev_ball"].astype(str).values
    S_b, N_b = df["batter_id"].values, df["non_striker_id"].values
    for i, (seq, pb) in enumerate(zip(seqs, pbs)):
        if dedup:
            seq = seq[-1:]
        for t in seq:  # bowler: every earlier ball of this over
            c = TOK2C.get(t)
            if c is not None:
                bowl_rows.append(i); bowl_cls.append(c)
        if not seq:   # first delivery of the over: prev_ball was the previous over (other bowler); over-end swap
            c = TOK2C.get(pb)
            if c is not None and pb != "W":
                bat_rows.append(i); bat_keys.append(S_b[i] if pb in ("1", "3") else N_b[i]); bat_cls.append(c)
            continue
        s, n = S_b[i], N_b[i]
        for t in reversed(seq):
            if t == "W" or t not in TOK2C:
                break
            if t in ("1", "3"):
                s, n = n, s
            bat_rows.append(i); bat_keys.append(s); bat_cls.append(TOK2C[t])
    return (np.array(bat_rows, int), np.array(bat_keys, dtype=object), np.array(bat_cls, int),
            np.array(bowl_rows, int), np.array(bowl_cls, int))


def _fold(m):
    return np.array([zlib.crc32(str(x).encode()) % K_FOLDS for x in np.asarray(m)])


def _agg(keys_src, groups_src, Rsrc, keys_app, groups_app, crossfit):
    """Smoothed mean residual per key from source records, excluding the applying row's own group (fold or row)."""
    d = pd.DataFrame(Rsrc)
    d["_n"] = 1.0
    tot = d.groupby(keys_src).sum()
    own = d.groupby([keys_src, groups_src]).sum()
    it = pd.Index(tot.index).get_indexer(keys_app)
    T = np.where(it[:, None] >= 0, tot.to_numpy()[np.maximum(it, 0)], 0.0)
    io = own.index.get_indexer(pd.MultiIndex.from_arrays([keys_app, groups_app]))
    O = np.where(io[:, None] >= 0, own.to_numpy()[np.maximum(io, 0)], 0.0)
    S = T - O
    return S[:, :-1] / (S[:, -1:] + ALPHA), S[:, -1]


def resid_form(df, S1):
    """df: rows of ONE season (train/valid with match_id, or test without). S1: (n, 7) stage-1 probabilities.
    Returns rx_* columns aligned to df.index."""
    df = df.reset_index(drop=True)
    S1 = np.asarray(S1, float)
    has_m = "match_id" in df.columns
    grp_row = _fold(df["match_id"]) if has_m else df["id"].astype(str).values
    br, bk, bc, wr, wc = _records(df, S1, dedup=DEDUP and has_m)
    out = {}
    # batter (faced balls, wicket excluded -> renormalise expectation over non-wicket classes)
    Eb = S1[br].copy(); Eb[:, 6] = 0; Eb /= Eb.sum(1, keepdims=True)
    Rb = np.eye(7)[bc] - Eb
    for role, col in (("bat", "batter_id"), ("ns", "non_striker_id")):
        v, n = _agg(bk, grp_row[br], Rb, df[col].values, grp_row, has_m)
        for k, c in enumerate(CLASSES):
            if c != "wicket":
                out[f"rx_{role}_{c}"] = v[:, k]
        out[f"rx_{role}_n"] = n
    Rw = np.eye(7)[wc] - S1[wr]
    v, n = _agg(df["bowler_id"].values[wr], grp_row[wr], Rw, df["bowler_id"].values, grp_row, has_m)
    for k, c in enumerate(CLASSES):
        out[f"rx_bowl_{c}"] = v[:, k]
    out["rx_bowl_n"] = n
    return pd.DataFrame(out)


def add_to(df, S1):
    """Per-season resid_form for a frame that may hold several seasons; aligned to df's positional order."""
    parts = []
    pos = np.arange(len(df))
    for s in pd.unique(df["season"]):
        m = (df["season"] == s).values
        r = resid_form(df[m], S1[m]); r.index = pos[m]; parts.append(r)
    return pd.concat(parts).sort_index().reset_index(drop=True)
