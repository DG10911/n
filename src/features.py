"""Cricket feature engineering that adapts to whatever column names the real data uses.

Each derived feature is built only if its inputs can be found. On release day, check the
printed "resolved columns" line and add any missing names to ALIASES.
"""
import numpy as np
import pandas as pd

# canonical name -> possible column names (matched case-insensitively, ignoring _ and spaces)
ALIASES = {
    "match": ["match_id", "match", "game_id", "matchid", "fixture_id"],
    "innings": ["innings", "inning", "innings_no", "innings_number"],
    "over": ["over", "over_no", "over_number", "overs"],
    "ball": ["ball", "ball_no", "ball_number", "ball_in_over", "delivery"],
    "score": ["score", "runs", "current_score", "team_score", "total_runs", "runs_so_far"],
    "wickets": ["wickets", "wickets_fallen", "wkts", "wickets_lost", "current_wickets"],
    "target": ["target", "target_score", "chase_target"],
    "runs_needed": ["runs_needed", "runs_required", "required_runs", "runs_to_win"],
    "balls_left": ["balls_left", "balls_remaining", "remaining_balls"],
    "batter": ["batter", "batsman", "striker", "batter_id", "batsman_id", "striker_id"],
    "bowler": ["bowler", "bowler_id"],
}


def _norm(s: str) -> str:
    return s.lower().replace("_", "").replace(" ", "")


def resolve(columns) -> dict:
    lookup = {_norm(c): c for c in columns}
    found = {}
    for canon, names in ALIASES.items():
        for n in names:
            if _norm(n) in lookup:
                found[canon] = lookup[_norm(n)]
                break
    return found


def add_features(df: pd.DataFrame, cols: dict, lookahead: bool = False) -> pd.DataFrame:
    """Add derived features. `df` holds train and test stacked together."""
    df = df.copy()
    c = cols
    num = lambda k: pd.to_numeric(df[c[k]], errors="coerce")

    if "over" in c and "ball" in c:
        over = num("over")
        # overs may be 0-indexed (15-19) or 1-indexed (16-20); treat max as the 20th over
        last_over = over.max()
        balls_bowled = (over - (last_over - 20) - 1) * 6 + num("ball")
        df["f_balls_bowled"] = balls_bowled
        if "balls_left" not in c:
            df["f_balls_left"] = (120 - balls_bowled).clip(lower=1)
    bl = num("balls_left").clip(lower=1) if "balls_left" in c else df.get("f_balls_left")

    if "score" in c:
        score = num("score")
        if "f_balls_bowled" in df:
            df["f_crr"] = score / df["f_balls_bowled"].clip(lower=1) * 6
        need = None
        if "runs_needed" in c:
            need = num("runs_needed")
        elif "target" in c:
            need = num("target") - score
            df["f_runs_needed"] = need
        if need is not None and bl is not None:
            df["f_rrr"] = need / bl * 6
            if "f_crr" in df:
                df["f_rr_gap"] = df["f_rrr"] - df["f_crr"]
            df["f_need_per_ball"] = need / bl
    if "wickets" in c:
        w = num("wickets")
        df["f_wkts_in_hand"] = 10 - w
        if bl is not None:
            df["f_balls_per_wkt_left"] = bl / (10 - w).clip(lower=1)

    # context from earlier balls in the same innings (known before the ball is bowled)
    seq_keys = [c[k] for k in ("match", "innings") if k in c]
    order = [c[k] for k in ("over", "ball") if k in c]
    if "match" in c and order and "score" in c:
        df["_row"] = np.arange(len(df))
        df = df.sort_values(seq_keys + order + ["_row"])
        g = df.groupby(seq_keys, sort=False)
        s = pd.to_numeric(df[c["score"]], errors="coerce")
        df["f_prev_runs"] = s - g[c["score"]].shift(1).astype(float)
        df["f_prev2_runs"] = g[c["score"]].shift(1).astype(float) - g[c["score"]].shift(2).astype(float)
        df["f_runs_last6"] = s - g[c["score"]].shift(6).astype(float)
        if "wickets" in c:
            wk = pd.to_numeric(df[c["wickets"]], errors="coerce")
            df["f_prev_wkt"] = wk - g[c["wickets"]].shift(1).astype(float)
            df["f_wkts_last6"] = wk - g[c["wickets"]].shift(6).astype(float)
        df["f_ball_idx_in_innings"] = g.cumcount()
        if lookahead:
            # The NEXT row's score/wickets give away this ball's result. Only use this if
            # the rules allow it and the test file holds consecutive balls; see README.
            df["f_next_runs"] = g[c["score"]].shift(-1).astype(float) - s
            if "wickets" in c:
                df["f_next_wkt"] = g[c["wickets"]].shift(-1).astype(float) - wk
        df = df.sort_values("_row").drop(columns="_row")
    return df


def frequency_encode(df: pd.DataFrame, cat_cols) -> pd.DataFrame:
    for col in cat_cols:
        df[f"f_freq_{col}"] = df[col].map(df[col].value_counts()).astype(float)
    return df
