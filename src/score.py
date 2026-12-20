"""Score a submission against known answers (only possible on fake data or your own hold-out).
Usage: python src/score.py out/<run>/submission.csv data/fake/_answers.csv
"""
import sys
import pandas as pd
from sklearn.metrics import f1_score

sub, ans = pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])
m = ans.merge(sub, on=ans.columns[0], suffixes=("_true", "_pred"))
assert len(m) == len(ans), "id mismatch"
print(f"macro-F1 = {f1_score(m.iloc[:, 1], m.iloc[:, 2], average='macro'):.4f}")
