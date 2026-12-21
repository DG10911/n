"""ML Super Over: features built for the real dataset's columns.

Test rows are single balls from different matches (no match_id), so everything here uses only the row
itself plus the side tables and labelled history from train. Nothing looks at neighbouring rows.
"""
import numpy as np
import pandas as pd

CLASSES = ["dot", "double", "extra", "four", "single", "six", "wicket"]
TOKENS = {".": "dot", "1": "one", "2": "two", "3": "three", "4": "four", "6": "six", "W": "wkt", "wd": "wd"}
TOKEN_RUNS = {".": 0, "1": 1, "2": 2, "3": 3, "4": 4, "6": 6, "W": 0, "wd": 1}


def load(data_dir):
    d = lambda f: pd.read_csv(f"{data_dir}/{f}")
    return d("train.csv"), d("test.csv"), d("players.csv"), d("venues.csv")


def _parse_over(s: pd.Series) -> pd.DataFrame:
    """'1 . 4 wd W' -> counts per token, runs so far, last tokens, streaks."""
    toks = s.fillna("").str.split()
    out = {f"ov_n_{v}": toks.map(lambda t, k=k: sum(x == k for x in t)) for k, v in TOKENS.items()}
    out = pd.DataFrame(out, index=s.index)
    out["ov_runs"] = toks.map(lambda t: sum(TOKEN_RUNS.get(x, 0) for x in t))
    out["ov_len"] = toks.map(len)
    out["ov_boundaries"] = out["ov_n_four"] + out["ov_n_six"]
    out["ov_last2"] = toks.map(lambda t: " ".join(t[-2:]) if t else "start")
    out["ov_wd_streak"] = toks.map(lambda t: next((i for i, x in enumerate(reversed(t)) if x != "wd"), len(t)))
    out["ov_dot_streak"] = toks.map(lambda t: next((i for i, x in enumerate(reversed(t)) if x != "."), len(t)))
    out["ov_since_boundary"] = toks.map(
        lambda t: next((i for i, x in enumerate(reversed(t)) if x in ("4", "6")), 99))
    return out


def _pace_spin(style: pd.Series) -> pd.Series:
    st = style.fillna("none").str.lower()
    return np.where(st.str.contains("spin|break|orthodox"), "spin",
                    np.where(st.eq("none"), "none", "pace"))


def base_features(df, players, venues):
    """Row-level features: match state, over so far, venue, player attributes and career stats."""
    X = pd.DataFrame(index=df.index)
    num = ["innings", "over", "ball", "delivery", "score", "wickets", "target", "balls_remaining",
           "batter_runs", "batter_balls", "non_striker_runs", "non_striker_balls", "bowler_balls",
           "bowler_runs", "bowler_wickets", "fielders_out", "dew", "temperature_c", "humidity"]
    for c in num:
        X[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ["league", "pitch", "field_plan", "prev_ball", "venue_id"]:
        X[c] = df[c].astype(str)

    bl = X["balls_remaining"].clip(lower=1)
    bowled = (120 - X["balls_remaining"]).clip(lower=1)
    X["runs_needed"] = X["target"] - X["score"]
    X["rrr"] = X["runs_needed"] / bl * 6
    X["crr"] = X["score"] / bowled * 6
    X["rr_gap"] = X["rrr"] - X["crr"]
    X["need_per_ball"] = X["runs_needed"] / bl
    X["chase_easy"] = (X["runs_needed"] <= X["balls_remaining"] * 0.8).astype(float).where(X["innings"] == 2)
    X["wkts_in_hand"] = 10 - X["wickets"]
    X["resources"] = X["balls_remaining"] * X["wkts_in_hand"]
    X["last_ball_inn"] = (X["balls_remaining"] <= 1).astype(int)
    X["last_ball_over"] = (X["ball"] == 6).astype(int)
    X["extras_this_over"] = X["delivery"] - X["ball"]
    X["bat_sr_inn"] = X["batter_runs"] / X["batter_balls"].clip(lower=1) * 100
    X["bat_new"] = (X["batter_balls"] < 4).astype(int)
    X["ns_sr_inn"] = X["non_striker_runs"] / X["non_striker_balls"].clip(lower=1) * 100
    X["bowl_econ_match"] = X["bowler_runs"] / X["bowler_balls"].clip(lower=1) * 6
    X["bowl_balls_left"] = 24 - X["bowler_balls"]
    X["bowl_last_over"] = (X["bowler_balls"] >= 18).astype(int)
    X = X.join(_parse_over(df["this_over"]))
    X["ov_last2"] = X["ov_last2"].astype(str)

    v = venues.set_index("venue_id")[["boundary_m", "altitude_m", "dew_prone"]]
    X = X.join(v, on="venue_id")

    p = players.set_index("player_id")
    season = pd.to_numeric(df["season"], errors="coerce")
    for role, col in [("bat", "batter_id"), ("ns", "non_striker_id"), ("bowl", "bowler_id")]:
        q = p.reindex(df[col].values)
        q.index = df.index
        X[f"{role}_role"] = q["role"].astype(str)
        X[f"{role}_age"] = season - q["born"]
        X[f"{role}_exp"] = season - q["debut_season"]
        if role in ("bat", "ns"):
            X[f"{role}_hand"] = q["bat_hand"].astype(str)
            X[f"{role}_career_sr"] = q["career_strike_rate"]
            X[f"{role}_career_avg"] = q["career_bat_avg"]
        else:
            X["bowl_style"] = q["bowl_style"].astype(str)
            X["bowl_type"] = _pace_spin(q["bowl_style"])
            X["bowl_career_econ"] = q["career_economy"]
            X["bowl_career_sr"] = q["career_bowl_sr"]
    X["hand_vs_style"] = X["bat_hand"] + "|" + X["bowl_style"]
    X["field_vs_type"] = X["field_plan"] + "|" + X["bowl_type"]
    X["bat_vs_bowl_skill"] = X["bat_career_sr"] / 100 * X["bowl_career_econ"]
    return X


def dyn_features(df, X):
    """Opt-in (--dyn) game-dynamics features that the base set lacks. Only the row's own columns are used.
    Known sequence = tokens of this_over, or [prev_ball] at the start of an over (prev_ball writes 3 runs as '2')."""
    seq = df["this_over"].fillna("").str.split()
    seq = [t if t else [pb] for t, pb in zip(seq, df["prev_ball"].astype(str))]
    runs = {".": 0, "1": 1, "2": 2, "3": 3, "4": 4, "6": 6, "W": 0, "wd": 1}
    o = pd.DataFrame(index=df.index)
    o["dy_last3"] = [" ".join(t[-3:]) for t in seq]
    o["dy_run_len"] = [next((i for i, x in enumerate(reversed(t)) if x != t[-1]), len(t)) for t in seq]
    o["dy_runs_last2"] = [sum(runs.get(x, 0) for x in t[-2:]) for t in seq]
    o["dy_runs_last3"] = [sum(runs.get(x, 0) for x in t[-3:]) for t in seq]
    o["dy_since_wkt"] = [next((i for i, x in enumerate(reversed(t)) if x == "W"), 9) for t in seq]
    for name, toks in [("bnd", ("4", "6")), ("wkt", ("W",)), ("dot", (".",)), ("wd", ("wd",)), ("rot", ("1", "2", "3"))]:
        o[f"dy_ewm_{name}"] = [sum(0.5 ** i for i, x in enumerate(reversed(t)) if x in toks) for t in seq]
    pb = df["prev_ball"].astype(str)
    press = pd.cut(X["rrr"], [-np.inf, 6, 9, 12, 15, np.inf], labels=False).fillna(-1).astype(int).astype(str)
    o["dy_pb_plan_pitch"] = pb + "|" + df["field_plan"].astype(str) + "|" + df["pitch"].astype(str)
    o["dy_pb_over_press"] = pb + "|" + df["over"].astype(str) + "|" + press
    o["dy_pb_first"] = pb + "|" + (X["ov_len"] == 0).astype(int).astype(str)
    o["dy_fo_plan"] = df["fielders_out"].astype(str) + "|" + df["field_plan"].astype(str)
    bl = X["balls_remaining"].clip(lower=1)
    o["dy_need_ratio"] = X["runs_needed"] / bl
    for t in (1.0, 1.5, 2.0, 3.0):
        o[f"dy_need_gt{t}"] = (o["dy_need_ratio"] > t).astype(float).where(X["innings"] == 2)
    o["dy_rrr_gt12"] = (X["rrr"] > 12).astype(float).where(X["innings"] == 2)
    o["dy_finish6"] = ((X["runs_needed"] <= 6) & (X["innings"] == 2)).astype(int)
    return o


# ----------------------------------------------------------------------------- player history (target encoding)

def history_keys(df, X):
    """Grouping keys whose per-class outcome rates are learned from labelled history."""
    return {
        "bat": df["batter_id"].astype(str),
        "bowl": df["bowler_id"].astype(str),
        "ns": df["non_striker_id"].astype(str),
        "bat_btype": df["batter_id"].astype(str) + "|" + X["bowl_type"].astype(str),
        "bowl_hand": df["bowler_id"].astype(str) + "|" + X["bat_hand"].astype(str),
        "bowl_plan": df["bowler_id"].astype(str) + "|" + X["field_plan"].astype(str),
        "bat_bowl": df["batter_id"].astype(str) + "|" + df["bowler_id"].astype(str),
        "venue": df["venue_id"].astype(str),
        "bowl_after": df["bowler_id"].astype(str) + "|" + df["prev_ball"].astype(str),
        # opt-in (not in the default set): --hist-add team team_btype bat_after
        "team": df["batting_team"].astype(str),
        "team_btype": df["batting_team"].astype(str) + "|" + X["bowl_type"].astype(str),
        "bat_after": df["batter_id"].astype(str) + "|" + df["prev_ball"].astype(str),
        # opt-in: state of the over so far (length, boundaries, wides, wickets, dots, last token). Within-over momentum
        # is strong and stable across seasons (P(boundary) 0.15/0.29/0.44/0.59 after 0/1/2/3 earlier boundaries;
        # extras non-monotone in earlier wides) and the trees under-fit its extremes.
        "ov_state": _over_state(df),
    }


OPTIONAL_KEYS = {"team", "team_btype", "bat_after", "ov_state"}


def _over_state(df):
    toks = df["this_over"].fillna("").str.split()
    pb = df["prev_ball"].astype(str)
    def key(t, p):
        if not t:
            return "start|" + p
        return "|".join([str(len(t)), str(min(sum(x in ("4", "6") for x in t), 3)), str(min(t.count("wd"), 3)),
                         str(min(t.count("W"), 2)), str(min(t.count("."), 3)), t[-1]])
    return pd.Series([key(t, p) for t, p in zip(toks, pb)], index=df.index)


def _rates(keys_fit, Y_fit, keys_apply, prior, alpha, wts=None):
    wts = np.ones(len(Y_fit)) if wts is None else np.asarray(wts, float)
    d = pd.DataFrame(Y_fit * wts[:, None])
    d["k"] = keys_fit.values
    g = d.groupby("k")
    sums = g.sum(); cnt = pd.Series(wts).groupby(keys_fit.values).sum().reindex(sums.index)
    rates = (sums.values + alpha * prior) / (cnt.values[:, None] + alpha)
    tab = pd.DataFrame(rates, index=sums.index)
    out = tab.reindex(keys_apply.values).values
    n = cnt.reindex(keys_apply.values).fillna(0).values
    return np.where(np.isnan(out), prior, out), n


def season_decay(src_seasons, target_season, decay):
    """Weight of a source row for a receiving season: decay^(|lag| - 1); None/1.0 = no decay."""
    if decay is None or decay == 1.0:
        return None
    return decay ** (np.abs(target_season - np.asarray(src_seasons)) - 1)


def add_history(X_fit, df_fit, y_fit, X_apply_list, df_apply_list, folds_fit, alpha=30, keep=None, decay=None):
    """Target-encode history keys. Rows in the fitting set are encoded from OTHER folds (folds = seasons, so
    a player's own season never leaks and some players look 'new', like 2026). Apply sets use all fit rows."""
    K = len(CLASSES)
    Y = np.eye(K)[y_fit]
    prior = Y.mean(0)
    kf = history_keys(df_fit, X_fit)
    ka = [history_keys(d, x) for d, x in zip(df_apply_list, X_apply_list)]
    names = keep or [k for k in kf if k not in OPTIONAL_KEYS]
    out_fit = {}
    out_apply = [dict() for _ in X_apply_list]
    for name in names:
        enc = np.zeros((len(X_fit), K))
        cnt = np.zeros(len(X_fit))
        sf = df_fit["season"].values
        for fit_idx, val_idx in folds_fit:
            r, n = _rates(kf[name].iloc[fit_idx], Y[fit_idx], kf[name].iloc[val_idx], prior, alpha,
                          season_decay(sf[fit_idx], sf[val_idx][0], decay))
            enc[val_idx], cnt[val_idx] = r, n
        for k, c in enumerate(CLASSES):
            out_fit[f"h_{name}_{c}"] = enc[:, k]
        out_fit[f"h_{name}_n"] = np.log1p(cnt)
        for j in range(len(X_apply_list)):
            r, n = _rates(kf[name], Y, ka[j][name], prior, alpha,
                          season_decay(sf, df_apply_list[j]["season"].values[0], decay))
            for k, c in enumerate(CLASSES):
                out_apply[j][f"h_{name}_{c}"] = r[:, k]
            out_apply[j][f"h_{name}_n"] = np.log1p(n)
    Xf = pd.concat([X_fit, pd.DataFrame(out_fit, index=X_fit.index)], axis=1)
    Xa = [pd.concat([x, pd.DataFrame(o, index=x.index)], axis=1) for x, o in zip(X_apply_list, out_apply)]
    # aggressiveness summaries that combine batter and bowler history
    for Z in [Xf, *Xa]:
        Z["h_boundary_mix"] = Z["h_bat_four"] + Z["h_bat_six"] + Z["h_bowl_four"] + Z["h_bowl_six"]
        Z["h_wkt_mix"] = Z["h_bat_wicket"] + Z["h_bowl_wicket"]
    return Xf, Xa


def to_model_frame(X):
    X = X.copy()
    for c in X.columns:
        if X[c].dtype == object or str(X[c].dtype) in ("str", "string"):
            X[c] = X[c].astype("category")
    return X
