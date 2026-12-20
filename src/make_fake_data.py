"""Generate a fake death-overs dataset so the pipeline can be tested before release.

The real column names are unknown until 21 Dec; this only exists to dry-run train.py.
Usage: python src/make_fake_data.py --out data/fake --matches 3000
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CLASSES = ["dot", "single", "double", "four", "six", "wicket", "extra"]
# base rates tilted so the final mix lands near real IPL death overs
# (dot 19.5, single 37.1, double 8.7, four 11.4, six 8.1, wicket 8.0, extra 7.2; .context/research/cricket_domain.md)
BASE = np.array([0.25, 0.37, 0.08, 0.10, 0.07, 0.06, 0.07])


def simulate(n_matches: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    batters = [f"BAT_{i:03d}" for i in range(400)]
    bowlers = [f"BOWL_{i:03d}" for i in range(250)]
    venues = [f"VENUE_{i:02d}" for i in range(30)]
    bat_skill = dict(zip(batters, rng.normal(0, 0.5, len(batters))))
    bowl_skill = dict(zip(bowlers, rng.normal(0, 0.5, len(bowlers))))
    bowl_wild = dict(zip(bowlers, rng.normal(0, 0.6, len(bowlers))))   # extras tendency
    bowl_speed = dict(zip(bowlers, rng.normal(135, 8, len(bowlers))))  # km/h
    matchup = {}                                                        # batter-vs-bowler edge

    rows = []
    for m in range(n_matches):
        venue = rng.choice(venues)
        pitch = rng.choice(["flat", "green", "dry", "slow"])
        for innings in (1, 2):
            score = int(rng.normal(130, 18))
            wkts = int(rng.integers(2, 7))
            target = int(rng.normal(175, 20)) if innings == 2 else -1
            striker = rng.choice(batters)
            faced = {}
            for over in range(16, 21):
                bowler = rng.choice(bowlers)
                for ball in range(1, 7):
                    if wkts >= 10:
                        break
                    balls_left = (20 - over) * 6 + (6 - ball) + 1
                    need = target - score if innings == 2 else np.nan
                    rrr = need / balls_left * 6 if innings == 2 else np.nan
                    field = rng.choice(["attacking", "balanced", "defensive"])
                    speed = bowl_speed[bowler] + rng.normal(0, 4)
                    logit = np.log(BASE).copy()
                    key = (striker, bowler)
                    if key not in matchup:
                        matchup[key] = rng.normal(0, 0.4)
                    settled = min(faced.get(striker, 0), 12) / 12        # set batters hit harder
                    aggr = (bat_skill[striker] - bowl_skill[bowler] + matchup[key]
                            + 0.5 * settled - 0.3 + (0.3 if pitch == "flat" else 0)
                            + (0.15 if ball == 6 else 0))
                    if innings == 2 and np.isfinite(rrr):
                        aggr += np.clip((rrr - 9) / 6, -1, 1.5)
                    logit[[3, 4]] += aggr
                    logit[5] += 0.4 * max(aggr, 0) - 0.4 * bat_skill[striker] + 0.05 * wkts
                    logit[0] -= 0.5 * aggr
                    logit[1] += 0.4 if field == "defensive" else 0
                    logit[6] += bowl_wild[bowler]
                    logit[5] += 0.03 * (speed - 135)
                    logit[3] += 0.02 * (speed - 135)
                    logit[5] -= 0.6 * settled
                    # real over-by-over shape: over 16 -> 20 wickets x2, sixes up, dots down
                    k = over - 16
                    logit[5] += 0.18 * k
                    logit[4] += 0.12 * k
                    logit[0] -= 0.08 * k
                    if over == 20 and ball == 6:
                        logit[5] += 0.8                                   # last-ball run-outs
                    if wkts >= 7:
                        logit[0] += 0.4
                        logit[4] -= 0.5
                    p = np.exp(logit) / np.exp(logit).sum()
                    y = rng.choice(len(CLASSES), p=p)
                    rows.append(dict(
                        match_id=m, innings=innings, over=over, ball=ball,
                        batter=striker, bowler=bowler, venue=venue, pitch_type=pitch,
                        field_setting=field, ball_speed=round(speed, 1), score=score, wickets=wkts,
                        target=target if innings == 2 else np.nan,
                        outcome=CLASSES[y],
                    ))
                    faced[striker] = faced.get(striker, 0) + 1
                    score += {0: 0, 1: 1, 2: 2, 3: 4, 4: 6, 5: 0, 6: 1}[y]
                    if y == 5:
                        wkts += 1
                        striker = rng.choice(batters)
                    elif y in (1, 6) and rng.random() < 0.5:
                        striker = rng.choice(batters)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/fake")
    ap.add_argument("--matches", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--noise", type=float, default=0.0, help="fraction of TRAIN labels flipped at random")
    ap.add_argument("--speed-scale", type=float, default=1.0, help="test ball_speed multiplied by this (artefact)")
    a = ap.parse_args()

    df = simulate(a.matches, a.seed)
    df.insert(0, "id", np.arange(len(df)))
    # split by match so test matches are unseen, like a real hold-out
    test_matches = df["match_id"].drop_duplicates().sample(frac=0.3, random_state=a.seed)
    is_test = df["match_id"].isin(test_matches)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train, test = df[~is_test].copy(), df[is_test].copy()
    if a.noise > 0:
        rng = np.random.default_rng(a.seed + 7)
        flip = rng.random(len(train)) < a.noise
        train.loc[flip, "outcome"] = rng.choice(CLASSES, flip.sum())
        print(f"flipped {flip.mean():.1%} of train labels")
    if a.speed_scale != 1.0:
        test["ball_speed"] = (test["ball_speed"] * a.speed_scale).round(1)
        print(f"test ball_speed scaled by {a.speed_scale}")
    train.to_csv(out / "train.csv", index=False)
    test.drop(columns="outcome").to_csv(out / "test.csv", index=False)
    test[["id", "outcome"]].rename(columns={"outcome": "label"}).to_csv(out / "_answers.csv", index=False)
    pd.DataFrame({"id": test["id"], "label": "dot"}).to_csv(out / "sample_submission.csv", index=False)
    print(f"train {train.shape}, test {test.shape} -> {out}")
    print(train["outcome"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
