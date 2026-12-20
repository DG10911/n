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


# fuzzy fallback: (must contain one of, must contain none of). Checked in this order.
FUZZY = {
    "runs_needed": (["need", "req", "towin"], ["rate", "rrr", "ball"]),
    "balls_left": (["ballsleft", "ballsrem", "remainingball", "ballstogo"], []),
    "target": (["target", "chase"], ["rate"]),
    "match": (["match", "game", "fixture"], ["type", "format", "date"]),
    "innings": (["inning"], []),
    "wickets": (["wicket", "wkt"], ["hand", "left", "remain", "bowler", "taken", "type", "kind", "rate"]),
    "score": (["score", "run", "total"], ["need", "req", "rate", "rrr", "crr", "left", "remain", "target", "conced",
                                          "last", "bat", "bowl", "striker", "this", "prev", "over", "ball"]),
    "over": (["over"], ["rate", "econ", "runs", "left", "remain", "bowl"]),
    "ball": (["ball", "delivery"], ["left", "remain", "faced", "type", "speed", "length", "line", "bowl", "togo"]),
    "batter": (["batter", "batsman", "striker", "batsmen"], ["hand", "style", "team", "pos", "order", "rate",
                                                             "avg", "run", "sr", "non", "type"]),
    "bowler": (["bowler"], ["type", "style", "arm", "team", "econ", "avg", "run", "rate", "kind"]),
}


def resolve(columns, verbose=True) -> dict:
    lookup = {_norm(c): c for c in columns}
    found = {}
    for canon, names in ALIASES.items():
        for n in names:
            if _norm(n) in lookup:
                found[canon] = lookup[_norm(n)]
                break
    used = set(found.values())
    for canon, (must, never) in FUZZY.items():
        if canon in found:
            continue
        for col in columns:
            n = _norm(col)
            if col not in used and n != "id" and any(m in n for m in must) and not any(x in n for x in never):
                found[canon] = col
                used.add(col)
                if verbose:
                    print(f"   fuzzy-matched {canon!r} -> {col!r} (check this is right; else edit ALIASES)")
                break
    return found


def _prior_sum(df, values, keys):
    """Sum of `values` over earlier rows of the same group (excludes the current row)."""
    v = pd.Series(values, index=df.index)
    prev = v.groupby([df[k] for k in keys], sort=False).shift(1).fillna(0)
    return prev.groupby([df[k] for k in keys], sort=False).cumsum()


def add_features(df: pd.DataFrame, cols: dict, lookahead: bool = False) -> pd.DataFrame:
    """Add derived features. `df` holds train and test stacked together."""
    df = df.copy()
    c = dict(cols)
    num = lambda k: pd.to_numeric(df[c[k]], errors="coerce")

    # cricket notation "16.3" = over 16, ball 3, when there is no separate ball column
    if "over" in c and "ball" not in c:
        ov = num("over")
        if ((ov % 1) > 0).any():
            df["f_over_int"] = np.floor(ov)
            df["f_ball_in_over"] = np.round((ov % 1) * 10)
            c["over"], c["ball"] = "f_over_int", "f_ball_in_over"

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
        df["f_tail_in"] = (w >= 7).astype(int)          # tail-enders: far more dots, fewer sixes
        if bl is not None:
            df["f_balls_per_wkt_left"] = bl / (10 - w).clip(lower=1)
            df["f_resources"] = bl * (10 - w)           # crude DL-style resources left
    if bl is not None:
        df["f_last_over"] = (bl <= 6).astype(int)      # wicket rate doubles in over 20
        df["f_last_ball_inn"] = (bl <= 1).astype(int)  # ~19% wickets on the final ball (run-outs)
    if "innings" in c and "target" in c and "score" in c:
        df["f_init_rrr_ratio"] = df.get("f_rrr", np.nan) / (num("target") / 20)   # behind/ahead of schedule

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
        df["f_runs_last12"] = s - g[c["score"]].shift(12).astype(float)
        if "over" in c and "ball" in c:
            # same over+ball as the previous row = previous delivery was illegal (wide/no-ball):
            # a free-hit / erratic-bowler signal, if the data repeats ball numbers after extras
            same = (df[c["over"]].eq(g[c["over"]].shift(1)) & df[c["ball"]].eq(g[c["ball"]].shift(1)))
            df["f_prev_illegal"] = same.astype(int)
        # runs off each earlier ball: row s's runs = score[s+1] - score[s], known once ball s+1 starts.
        # Only ever summed over rows strictly before the current one (shift(1)), so no leakage.
        own_runs = (g[c["score"]].shift(-1).astype(float) - s)
        # outcomes of EARLIER balls, rebuilt from score/wicket deltas (prev_runs = runs off the previous ball)
        prev = df["f_prev_runs"]
        pw = df["f_prev_wkt"] if "f_prev_wkt" in df else pd.Series(0, index=df.index)
        keys_now = [df[k] for k in seq_keys]
        boundary = prev.isin([4, 6]).astype(float)
        dot = ((prev == 0) & (pw.fillna(0) == 0)).astype(float)
        blk = boundary.groupby(keys_now, sort=False).cumsum()            # boundary count so far
        df["f_balls_since_boundary"] = df.groupby([*keys_now, blk], sort=False).cumcount()
        nd = (1 - dot).groupby(keys_now, sort=False).cumsum()
        df["f_dot_streak"] = df.groupby([*keys_now, nd], sort=False).cumcount()
        if "over" in c:
            ov = [*seq_keys, c["over"]]
            df["f_runs_this_over"] = s - df.groupby(ov, sort=False)[c["score"]].transform("first").astype(float)
            df["f_ball_in_over_idx"] = df.groupby(ov, sort=False).cumcount()
        if "batter" in c:
            bk = [*seq_keys, c["batter"]]
            df["f_bat_balls_faced"] = df.groupby(bk, sort=False).cumcount()
            df["f_bat_runs_so_far"] = _prior_sum(df, own_runs, bk)
            df["f_bat_sr_so_far"] = df["f_bat_runs_so_far"] / df["f_bat_balls_faced"].clip(lower=1) * 100
        if "bowler" in c:
            wk_k = [*seq_keys, c["bowler"]]
            df["f_bowl_balls_in_inn"] = df.groupby(wk_k, sort=False).cumcount()
            df["f_bowl_runs_conceded"] = _prior_sum(df, own_runs, wk_k)
            df["f_bowl_econ_so_far"] = df["f_bowl_runs_conceded"] / df["f_bowl_balls_in_inn"].clip(lower=1) * 6
        if lookahead:
            # The NEXT row's score/wickets give away this ball's result. Only use this if
            # the rules allow it and the test file holds consecutive balls; see README.
            df["f_next_runs"] = g[c["score"]].shift(-1).astype(float) - s
            if "wickets" in c:
                df["f_next_wkt"] = g[c["wickets"]].shift(-1).astype(float) - wk
        df = df.sort_values("_row").drop(columns="_row")

    if "batter" in c and "bowler" in c:
        # matchup id; becomes a high-cardinality column that train.py target-encodes
        df["pair_bat_bowl"] = df[c["batter"]].astype(str) + "|" + df[c["bowler"]].astype(str)
    return df


def frequency_encode(df: pd.DataFrame, cat_cols) -> pd.DataFrame:
    for col in cat_cols:
        df[f"f_freq_{col}"] = df[col].map(df[col].value_counts()).astype(float)
    return df
