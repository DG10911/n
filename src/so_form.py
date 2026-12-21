"""Same-season player form from the rows' own pre-ball snapshot columns (opt-in experiment).

Every row carries in-match, pre-ball figures: batter_runs/balls, non_striker_runs/balls, bowler_runs/balls/wickets
and this_over (the current bowler's balls so far this over). Aggregated over OTHER matches of the same season, they
estimate each player's form in that season. For 2026 the only same-season source is test.csv itself (one row per
match, inputs only, no labels). For training seasons the same columns are aggregated leave-one-match-out with M3
test-sampling weights, so a row never sees anything from its own match.
"""
import os

import numpy as np
import pandas as pd

TOKS = [".", "1", "2", "4", "6", "W", "wd"]
# test.csv has one snapshot per match from 30,000 matches. Training-season weights are scaled to the same total, so a
# player's support (and so the smoothing) is on the same scale in training and test.
N_TEST_ROWS = 30000


def _m3(df):
    n_inn = df.groupby(["match_id", "innings"])["id"].transform("size")
    n_av = df.groupby("match_id")["innings"].transform("nunique")
    return (1.0 / (n_av * n_inn)).values


def _lomo(keys, match, vals, w):
    """Leave-one-match-out weighted sums per key. vals: (n, m) array. Returns (n, m) sums over other matches."""
    V = vals * w[:, None]
    tot = pd.DataFrame(V).groupby(keys.values).transform("sum").values
    own = pd.DataFrame(V).groupby([keys.values, match.values]).transform("sum").values
    return tot - own


def _season_form(d, w):
    match = d["_m"]
    o = pd.DataFrame(index=d.index)
    # batting: striker and non-striker snapshots both describe the player's batting this season
    long_key = pd.concat([d["batter_id"], d["non_striker_id"]], ignore_index=True)
    long_m = pd.concat([match, match], ignore_index=True)
    long_v = np.r_[d[["batter_runs", "batter_balls"]].to_numpy(float), d[["non_striker_runs", "non_striker_balls"]].to_numpy(float)]
    long_v = np.c_[long_v, np.ones(len(long_v))]
    S = _lomo(long_key, long_m, np.nan_to_num(long_v), np.r_[w, w])
    sr0 = np.nansum(long_v[:, 0] * np.r_[w, w]) / np.nansum(long_v[:, 1] * np.r_[w, w])
    n = len(d)
    k_balls = 60.0
    for role, sl in (("bat", slice(0, n)), ("ns", slice(n, 2 * n))):
        s = S[sl]
        avg_balls = s[:, 1] / np.maximum(s[:, 2], 1e-9)
        o[f"fm_{role}_sr"] = (s[:, 0] + k_balls * sr0) / (s[:, 1] + k_balls)
        o[f"fm_{role}_ballsper"] = np.where(s[:, 2] > 0, avg_balls, np.nan)
    # bowling: figures this match so far + the token mix of this_over (all bowled by the current bowler)
    toks = d["this_over"].fillna("").str.split()
    T = np.array([[t.count(x) for x in TOKS] for t in toks], float)
    bv = np.c_[d[["bowler_runs", "bowler_balls", "bowler_wickets"]].to_numpy(float), T, T.sum(1)]
    B = _lomo(d["bowler_id"], match, np.nan_to_num(bv), w)
    econ0 = np.nansum(bv[:, 0] * w) / np.nansum(bv[:, 1] * w)
    wk0 = np.nansum(bv[:, 2] * w) / np.nansum(bv[:, 1] * w)
    o["fm_bowl_econ"] = (B[:, 0] + 60 * econ0) / (B[:, 1] + 60)
    o["fm_bowl_wkt"] = (B[:, 2] + 60 * wk0) / (B[:, 1] + 60)
    p0 = (T * w[:, None]).sum(0) / (T.sum(1) * w).sum()
    k_t = 30.0
    for j, x in enumerate(TOKS):
        name = {".": "dot", "W": "wkt"}.get(x, x)
        o[f"fm_bowl_t_{name}"] = (B[:, 3 + j] + k_t * p0[j]) / (B[:, 3 + len(TOKS)] + k_t)
    if FACED:
        o = pd.concat([o, _faced_form(d, w)], axis=1)
    if os.environ.get("FORM_EXTRA") == "1":
        o = pd.concat([o, _extra_form(d, w, T)], axis=1)
    return o


def _lomo_lookup(key_src, m_src, V, key_app, m_app):
    """Sums of V over source records grouped by key, minus the applying row's own match."""
    g = pd.DataFrame(V).groupby([key_src, m_src]).sum()
    tot = g.groupby(level=0).sum()
    it = pd.Index(tot.index).get_indexer(key_app)
    S = np.where(it[:, None] >= 0, tot.to_numpy()[np.maximum(it, 0)], 0.0)
    io = g.index.get_indexer(pd.MultiIndex.from_arrays([key_app, m_app]))
    return S - np.where(io[:, None] >= 0, g.to_numpy()[np.maximum(io, 0)], 0.0)


def _extra_form(d, w, T):
    """FORM_EXTRA=1: same-season token mix by batting team, bowling team and venue (this_over tokens), and the
    batter's faced mix split by the current bowler's type (pace/spin; within-over balls only, same bowler)."""
    o = pd.DataFrame(index=d.index)
    m = d["_m"].values
    V = np.c_[T, T.sum(1)] * w[:, None]
    p0 = V[:, :-1].sum(0) / V[:, -1].sum()
    for nm, col in (("bt", "batting_team"), ("bw", "bowling_team"), ("vn", "venue_id")):
        S = _lomo_lookup(d[col].values, m, V, d[col].values, m)
        for j, x in enumerate(TOKS):
            o[f"fm_{nm}_t_{ {'.': 'dot', 'W': 'wkt'}.get(x, x)}"] = (S[:, j] + 200 * p0[j]) / (S[:, -1] + 200)
    if "_btype" in d.columns:
        pb = d["prev_ball"].astype(str).where(d["prev_ball"].notna(), "")
        first = d["this_over"].fillna("").str.strip().eq("")
        use = (pb.isin(FTOKS) & ~first).to_numpy()
        fb = np.where(pb.eq("1"), d["non_striker_id"].values, d["batter_id"].values)
        key = np.where(use, fb.astype(str) + "|" + d["_btype"].astype(str).values, "__none__")
        F = np.stack([(pb == t).to_numpy(float) for t in FTOKS], 1) * use[:, None]
        Vf = np.c_[F, F.sum(1)] * w[:, None]
        q0 = Vf[:, :-1].sum(0) / Vf[:, -1].sum()
        app = d["batter_id"].astype(str).values + "|" + d["_btype"].astype(str).values
        S = _lomo_lookup(key, m, Vf, app, m)
        for j, x in enumerate(FTOKS):
            o[f"fm_bat_ft_{ {'.': 'dot'}.get(x, x)}"] = (S[:, j] + 15 * q0[j]) / (S[:, -1] + 15)
    return o


FACED = True
FTOKS = [".", "1", "2", "4", "6", "wd"]


def _faced_form(d, w):
    """Who faced the previous ball follows from the strike rules and the row's own columns: inside an over a
    non-rotating outcome (dot, 2, 4, 6, wide) leaves the same striker and a single swaps ends; at the first delivery
    of an over the over-end swap reverses that. Wickets are skipped (the batter who faced it is gone). This gives
    each batter's outcome mix on balls they faced, from other matches of the same season (test.csv for 2026)."""
    pb = d["prev_ball"].astype(str).where(d["prev_ball"].notna(), "")
    first = d["this_over"].fillna("").str.strip().eq("")
    if os.environ.get("FORM_VERSION", "2") == "3":
        return _faced_walk(d, w, pb, first)
    rot = pb.isin(["1"])
    use = pb.isin(FTOKS)
    striker_faced = rot == first  # within over: not rotated -> striker; first ball of over: rotated -> striker
    faced_by = d["batter_id"].where(striker_faced, d["non_striker_id"])
    T = np.stack([(pb == t).to_numpy(float) for t in FTOKS], 1) * use.to_numpy(float)[:, None]
    T = np.c_[T, T.sum(1)]
    key = faced_by.where(use, "__none__")
    return _faced_lookup(d, w, key.values, d["_m"].values, T)


def _faced_walk(d, w, pb, first):
    """FORM_VERSION=3: attribute every ball of this_over (walking back from the current striker with the strike
    rules, stopping at a wicket) plus prev_ball at the first delivery of an over. Long format: one record per
    attributed ball, carrying the row's weight and match."""
    keys, mats, toks, ws = [], [], [], []
    S, N = d["batter_id"].values, d["non_striker_id"].values
    mv = d["_m"].values
    for i, (seq, p, f) in enumerate(zip(d["this_over"].fillna("").str.split(), pb.values, first.values)):
        if f:
            if p in FTOKS:
                keys.append(S[i] if p == "1" else N[i]); mats.append(mv[i]); toks.append(p); ws.append(w[i])
            continue
        s, n = S[i], N[i]
        for t in reversed(seq):
            if t == "W" or t not in FTOKS:
                break
            if t == "1":
                s, n = n, s  # before this ball the ends were swapped
            keys.append(s); mats.append(mv[i]); toks.append(t); ws.append(w[i])
    toks = np.array(toks)
    T = np.stack([(toks == t).astype(float) for t in FTOKS], 1)
    T = np.c_[T, T.sum(1)]
    return _faced_lookup(d, np.array(ws), np.array(keys, dtype=object), np.array(mats, dtype=object), T)


def _faced_lookup(d, w, key, match, T):
    # LOMO sums per facing player, then looked up for this row's striker and non-striker
    V = T * w[:, None]
    g = pd.DataFrame(V).groupby([key, match]).sum()
    tot = g.groupby(level=0).sum()
    p0 = V[:, :-1].sum(0) / V[:, -1].sum()
    o = pd.DataFrame(index=d.index)
    k = 20.0
    for role, col in (("bat", "batter_id"), ("ns", "non_striker_id")):
        idx_tot = pd.Index(tot.index).get_indexer(d[col].values)
        S = np.where(idx_tot[:, None] >= 0, tot.to_numpy()[np.maximum(idx_tot, 0)], 0.0)
        mi = pd.MultiIndex.from_arrays([d[col].values, d["_m"].values])
        idx_own = g.index.get_indexer(mi)
        own = np.where(idx_own[:, None] >= 0, g.to_numpy()[np.maximum(idx_own, 0)], 0.0)
        S = S - own
        for j, t in enumerate(FTOKS):
            name = {".": "dot"}.get(t, t)
            o[f"fm_{role}_f_{name}"] = (S[:, j] + k * p0[j]) / (S[:, -1] + k)
        o[f"fm_{role}_f_bnd"] = (S[:, 3] + S[:, 4] + k * (p0[3] + p0[4])) / (S[:, -1] + k)
    return o


def form_features(df, players=None):
    """df = train.csv (has match_id) or test.csv (one row per match). Returns fm_* columns aligned to df.index."""
    d = df.copy()
    if players is not None:
        from so_features import _pace_spin
        st = d["bowler_id"].map(players.set_index("player_id")["bowl_style"])
        d["_btype"] = _pace_spin(st)
    if "match_id" in d.columns:
        d["_m"] = d["match_id"]
        parts = []
        for _, g in d.groupby("season", sort=False):
            w = _m3(g)
            parts.append(_season_form(g, w * (N_TEST_ROWS / w.sum())))
        return pd.concat(parts).loc[df.index]
    d["_m"] = d["id"]
    return _season_form(d, np.ones(len(d)))
