"""Turn data/fake into awkward variants to check the pipeline copes with real-world formats.
Usage: python scripts/stress_variants.py   -> data/stress_<name>/
"""
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

src = Path("data/fake")
tr, te, ss = (pd.read_csv(src / f) for f in ("train.csv", "test.csv", "sample_submission.csv"))
rng = np.random.default_rng(1)


def save(name, tr, te, ss, fmt="csv", label="outcome"):
    d = Path(f"data/stress_{name}")
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    if fmt == "parquet":
        tr.to_parquet(d / "train.parquet"); te.to_parquet(d / "test.parquet")
    else:
        tr.to_csv(d / "train.csv", index=False); te.to_csv(d / "test.csv", index=False)
    ss.to_csv(d / "sample_submission.csv", index=False)
    print("wrote", d, tr.shape, te.shape)


codes = {"dot": "0", "single": "1", "double": "2", "four": "4", "six": "6", "wicket": "W", "extra": "X"}
# 1. cricket-code labels, renamed columns, int player ids, over in 16.3 notation, shuffled test, NaNs
a, b = tr.copy(), te.copy()
for df in (a, b):
    df["batsman_id"] = df.pop("batter").str[4:].astype(int)
    df["bowler_id"] = df.pop("bowler").str[5:].astype(int)
    df["over"] = (df["over"] - 1) + df.pop("ball") / 10          # 15.1 .. 19.6
    df.rename(columns={"score": "current_runs", "wickets": "wkts_fallen", "match_id": "game_id"}, inplace=True)
    df.loc[df.sample(frac=0.03, random_state=0).index, "pitch_type"] = np.nan
a["result"] = a.pop("outcome").map(codes)
b = b.sample(frac=1, random_state=0)
s = ss.sample(frac=1, random_state=1).assign(label="0")
save("codes", a, b, s)

# 2. no match id / no sequence info, row-level random split (test matches overlap train)
full = pd.concat([tr, te.assign(outcome=None)])
lab = pd.read_csv(src / "_answers.csv").set_index("id")["label"]
full.loc[full.outcome.isna(), "outcome"] = full.loc[full.outcome.isna(), "id"].map(lab)
full = full.drop(columns=["match_id", "innings", "ball"]).sample(frac=1, random_state=2)
cut = int(len(full) * 0.7)
a, b = full.iloc[:cut], full.iloc[cut:].drop(columns="outcome")
save("noseq", a, b, pd.DataFrame({"id": b["id"], "label": "dot"}))

# 3. parquet, integer-coded target 0..6, id column called row_id
a, b = tr.rename(columns={"id": "row_id"}), te.rename(columns={"id": "row_id"})
m = {k: i for i, k in enumerate(codes)}
a["target_class"] = a.pop("outcome").map(m)
save("parquet", a, b, pd.DataFrame({"row_id": b["row_id"], "target_class": 0}), fmt="parquet")
