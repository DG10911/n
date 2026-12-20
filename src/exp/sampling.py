"""Phase 2: which sampling mechanism turns 'every ball of 4,600 matches' into a test-like set of single balls?
Each mechanism = a weight per train row. Compare weighted train vs test with total-variation distances and a
domain classifier (AUC 0.5 = indistinguishable). Also report the implied label mix under each mechanism."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

D = Path("data/real")
tr = pd.read_csv(D / "train.csv"); te = pd.read_csv(D / "test.csv")
for d in (tr, te):
    d["runs_needed"] = d.target - d.score
    d["extras_ov"] = d.delivery - d.ball
    d["ov_len"] = d.this_over.fillna("").str.split().map(len)
    d["wkts_b"] = d.wickets.clip(upper=9)
g_m = tr.groupby("match_id"); g_i = tr.groupby(["match_id", "innings"]); g_o = tr.groupby(["match_id", "innings", "over"])
n_match = g_m.id.transform("size"); n_inn = g_i.id.transform("size"); n_ov = g_o.id.transform("size")
inn_avail = g_m.innings.transform("nunique"); ov_in_inn = g_i.over.transform("nunique")
legal = tr.label != "extra"
# legal balls per innings (death overs) for a "uniform legal ball" variant
n_inn_legal = legal.groupby([tr.match_id, tr.innings]).transform("sum")
W = {
    "M1 uniform delivery": np.ones(len(tr)),
    "M2 match -> delivery": 1 / n_match,
    "M3 match -> innings -> delivery": 1 / (inn_avail * n_inn),
    "M4 match -> innings -> over -> delivery": 1 / (inn_avail * ov_in_inn * n_ov),
}
# existing cell weights (innings x over x wicket bucket), fitted to test
def cell(X): return X.innings.astype(str) + "_" + X.over.astype(str) + "_" + pd.cut(X.wickets, [-1, 3, 6, 10], labels=False).astype(str)
ratio = te.pipe(cell).value_counts(normalize=True) / tr.pipe(cell).value_counts(normalize=True)
W["M5 existing cell weights (fit to test)"] = tr.pipe(cell).map(ratio).fillna(1).values
print("matches with 1 innings of death overs:", (g_m.innings.nunique() == 1).mean().round(4),
      "| death balls per innings: inn1 mean", g_i.size().xs(1, level=1).mean().round(1), " inn2 mean", g_i.size().xs(2, level=1).mean().round(1))
print("innings-2 death balls distribution (share of innings with < 30 legal balls):", (n_inn_legal[tr.innings == 2].groupby([tr.match_id]).first() < 30).mean().round(3))

def tv(a, wa, b):
    pa = pd.Series(wa).groupby(a.values).sum(); pa /= pa.sum()
    pb = b.value_counts(normalize=True)
    return 0.5 * pa.subtract(pb, fill_value=0).abs().sum()
num_bins = {"score": [-1, 100, 120, 140, 160, 180, 400], "runs_needed": [-1, 10, 20, 30, 40, 60, 200],
            "balls_remaining": [0, 6, 12, 18, 24, 30], "batter_balls": [-1, 3, 10, 20, 30, 100], "bowler_balls": [-1, 6, 12, 18, 24, 60]}
cats = ["innings", "over", "ball", "extras_ov", "wkts_b", "prev_ball", "ov_len", "fielders_out", "field_plan", "pitch", "dew"]
rows = {}
for name, w in W.items():
    w = np.asarray(w, float)
    r = {c: tv(tr[c].astype(str), w, te[c].astype(str)) for c in cats}
    for c, bins in num_bins.items():
        r[c] = tv(pd.cut(tr[c], bins).astype(str), w, pd.cut(te[c], bins).astype(str))
    r["inn x over x wkts_b"] = tv(tr.innings.astype(str) + tr.over.astype(str) + tr.wkts_b.astype(str), w,
                                 te.innings.astype(str) + te.over.astype(str) + te.wkts_b.astype(str))
    r["mean TV"] = np.mean([v for k, v in r.items()])
    rows[name] = r
T = pd.DataFrame(rows).T
pd.set_option("display.width", 250)
print("\nTOTAL VARIATION distance, weighted train vs test (lower = closer)")
print(T.round(4).to_string())

# domain classifier: test vs weighted train, generic features only (no ids / season)
F = ["innings", "over", "ball", "extras_ov", "wickets", "balls_remaining", "score", "runs_needed", "target", "batter_runs",
     "batter_balls", "non_striker_runs", "non_striker_balls", "bowler_balls", "bowler_runs", "bowler_wickets",
     "fielders_out", "dew", "ov_len"]
cat = ["prev_ball", "field_plan", "pitch", "league"]
X = pd.concat([tr[F + cat], te[F + cat]], ignore_index=True)
for c in cat: X[c] = X[c].astype("category")
y = np.r_[np.zeros(len(tr)), np.ones(len(te))]
print("\nDOMAIN CLASSIFIER AUC (test vs weighted train; 3-fold; 0.5 = indistinguishable)")
for name, w in W.items():
    w = np.asarray(w, float); w = w / w.sum() * len(te)          # train mass == test mass
    sw = np.r_[w, np.ones(len(te))]
    oof = np.zeros(len(y))
    for fi, vi in StratifiedKFold(3, shuffle=True, random_state=0).split(X, y):
        m = lgb.train(dict(objective="binary", learning_rate=0.1, num_leaves=31, min_child_samples=200, verbose=-1, num_threads=3, seed=0),
                      lgb.Dataset(X.iloc[fi], y[fi], weight=sw[fi]), 200)
        oof[vi] = m.predict(X.iloc[vi])
    print(f"  {name:42s} AUC={roc_auc_score(y, oof, sample_weight=sw):.4f}")

print("\nIMPLIED LABEL MIX under each mechanism (train labels, weighted)")
L = pd.DataFrame({n: pd.Series(np.asarray(w, float)).groupby(tr.label.values).sum() / np.sum(w) for n, w in W.items()}).T
print(L.round(4).to_string())
print("\nsame, 2025 season only:")
m25 = (tr.season == 2025).values
L25 = pd.DataFrame({n: pd.Series(np.asarray(w, float)[m25]).groupby(tr.label.values[m25]).sum() / np.asarray(w, float)[m25].sum() for n, w in W.items()}).T
print(L25.round(4).to_string())
