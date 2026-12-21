"""Leak-free same-season form: match-grouped K-fold cross-fitting for training/validation seasons.

so_form._lomo / _lomo_lookup / _faced_lookup aggregate "season total minus own match". Within one key the only
variation of that value is the row's own match, and the own match's later snapshot rows (batter_runs, prev_ball,
this_over) contain the row's label, so the feature carries a reversed copy of the own outcome (see
.context/team/LEAK_ALERT.md). Here rows in fold f get aggregates over the OTHER folds only: within a fold the value is
constant per key, so it cannot depend on the row's own match. Test (2026, one pre-ball row per match) keeps the
original own-row exclusion, which is harmless there.

Weighting (FORM_WEIGHT env): "m3" (default; M3 weights scaled so the season sums to N_TEST_ROWS, as so_form) or
"all" (weight 1 per row: every death-over snapshot of the other matches, closer to the test-side precision).
"""
import os
import zlib

import numpy as np
import pandas as pd

import so_form

K_FOLDS = int(os.environ.get("FORM_FOLDS", "5"))
_STATE = {"xf": False}
_orig = {n: getattr(so_form, n, None) for n in ("_lomo", "_lomo_lookup", "_faced_lookup")}


def _fold(match):
    return np.array([zlib.crc32(str(m).encode()) % K_FOLDS for m in np.asarray(match)])


def _other_fold_sums(key_src, m_src, V, key_app, m_app):
    """Sums of V over source records with the same key whose match is in a different fold than the applying row."""
    fs, fa = _fold(m_src), _fold(m_app)
    V = np.asarray(V, float)
    df = pd.DataFrame(V)
    tot = df.groupby(np.asarray(key_src)).sum()
    kf = df.groupby([np.asarray(key_src), fs]).sum()
    it = pd.Index(tot.index).get_indexer(np.asarray(key_app))
    S = np.where(it[:, None] >= 0, tot.to_numpy()[np.maximum(it, 0)], 0.0)
    io = kf.index.get_indexer(pd.MultiIndex.from_arrays([np.asarray(key_app), fa]))
    return S - np.where(io[:, None] >= 0, kf.to_numpy()[np.maximum(io, 0)], 0.0)


def _lomo(keys, match, vals, w):
    if not _STATE["xf"]:
        return _orig["_lomo"](keys, match, vals, w)
    k = np.asarray(keys.values if hasattr(keys, "values") else keys)
    m = np.asarray(match.values if hasattr(match, "values") else match)
    return _other_fold_sums(k, m, np.asarray(vals, float) * np.asarray(w)[:, None], k, m)


def _lomo_lookup(key_src, m_src, V, key_app, m_app):
    if not _STATE["xf"]:
        return _orig["_lomo_lookup"](key_src, m_src, V, key_app, m_app)
    return _other_fold_sums(key_src, m_src, V, key_app, m_app)


def _faced_lookup(d, w, key, match, T):
    if not _STATE["xf"]:
        return _orig["_faced_lookup"](d, w, key, match, T)
    V = T * np.asarray(w)[:, None]
    p0 = V[:, :-1].sum(0) / V[:, -1].sum()
    o = pd.DataFrame(index=d.index)
    k = 20.0
    for role, col in (("bat", "batter_id"), ("ns", "non_striker_id")):
        S = _other_fold_sums(np.asarray(key), np.asarray(match), V, d[col].values, d["_m"].values)
        for j, t in enumerate(so_form.FTOKS):
            o[f"fm_{role}_f_{ {'.': 'dot'}.get(t, t)}"] = (S[:, j] + k * p0[j]) / (S[:, -1] + k)
        o[f"fm_{role}_f_bnd"] = (S[:, 3] + S[:, 4] + k * (p0[3] + p0[4])) / (S[:, -1] + k)
    return o


so_form._lomo, so_form._lomo_lookup, so_form._faced_lookup = _lomo, _lomo_lookup, _faced_lookup


def form_features(df, players=None):
    """Like so_form.form_features, with K-fold cross-fitting on seasons that have match_id."""
    d = df.copy()
    if players is not None:
        from so_features import _pace_spin
        d["_btype"] = _pace_spin(d["bowler_id"].map(players.set_index("player_id")["bowl_style"]))
    mode = os.environ.get("FORM_WEIGHT", "m3")
    if "match_id" in d.columns:
        d["_m"] = d["match_id"]
        parts = []
        _STATE["xf"] = True
        try:
            for _, g in d.groupby("season", sort=False):
                if mode == "all":
                    w = np.ones(len(g))
                else:
                    w = so_form._m3(g)
                    w = w * (so_form.N_TEST_ROWS / w.sum())
                # the pool is (K-1)/K of the season: rescale so the support matches a full season
                parts.append(so_form._season_form(g, w * K_FOLDS / (K_FOLDS - 1)))
        finally:
            _STATE["xf"] = False
        return pd.concat(parts).loc[df.index]
    d["_m"] = d["id"]
    return so_form._season_form(d, np.ones(len(d)))
