"""Validate a submission exactly like Hack4Hack's server does, then log the upload.

Run BEFORE every upload:
  python src/check_submission.py out/r1_blend/submission.csv --data data/real
After the score appears, record it (keeps the upload log + hash needed to prove reproducibility):
  python src/check_submission.py out/r1_blend/submission.csv --data data/real --log 0.2734

Checks (from past Hack4Hack problem statements): header exactly id,label; one row per test id, each once;
labels spelled exactly (lowercase); .csv; at most 15 MB; every class predicted at least sometimes.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from train import find_file, read

ALLOWED = ["dot", "single", "double", "four", "six", "wicket", "extra"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("--data", default="data/real")
    ap.add_argument("--labels", nargs="*", default=None, help="allowed labels (default: the 7 from the brief)")
    ap.add_argument("--log", type=float, default=None, metavar="PUBLIC_SCORE", help="append to out/uploads.csv")
    a = ap.parse_args()

    p = Path(a.submission)
    errors, warns = [], []
    if p.suffix != ".csv":
        errors.append("file must end in .csv")
    mb = p.stat().st_size / 1e6
    if mb > 15:
        errors.append(f"file is {mb:.1f} MB (> 15 MB limit)")
    sub = pd.read_csv(p, dtype=str, keep_default_na=False)
    d = Path(a.data)
    test = read(find_file(d, "test"))
    ss_p = find_file(d, "sample", "submission")
    sample = pd.read_csv(ss_p, dtype=str, keep_default_na=False) if ss_p else None

    exp_cols = list(sample.columns) if sample is not None else ["id", "label"]
    if list(sub.columns) != exp_cols:
        errors.append(f"header {list(sub.columns)} != expected {exp_cols}")
    idc, labc = sub.columns[0], sub.columns[-1]
    ids_expected = (sample[exp_cols[0]] if sample is not None else test["id"].astype(str)).astype(str)
    if len(sub) != len(ids_expected):
        errors.append(f"{len(sub)} rows, expected {len(ids_expected)}")
    if sub[idc].duplicated().any():
        errors.append(f"{sub[idc].duplicated().sum()} duplicate ids")
    missing = set(ids_expected) - set(sub[idc])
    extra = set(sub[idc]) - set(ids_expected)
    if missing or extra:
        errors.append(f"{len(missing)} test ids missing, {len(extra)} unknown ids")

    allowed = a.labels or ALLOWED
    bad = sorted(set(sub[labc]) - set(allowed))
    if bad:
        hint = " (case differs: convert with .str.lower())" if {b.lower() for b in bad} <= set(allowed) else ""
        if a.labels is None and sample is not None and not (set(sample[labc]) <= set(ALLOWED)):
            warns.append(f"labels {bad} not in the brief's list, but the sample uses {sorted(set(sample[labc]))[:8]}: "
                         "check the problem statement and pass --labels")
        else:
            errors.append(f"labels not allowed: {bad[:10]}{hint}")
    dist = sub[labc].value_counts(normalize=True)
    never = [l for l in allowed if l not in dist.index]
    if never and not bad:
        warns.append(f"never predicts {never}: each such class scores F1 = 0 in macro-F1")

    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    print(f"file: {p}  ({mb:.2f} MB, sha256 {sha[:16]}…)")
    print("prediction mix:", dist.round(3).to_dict())
    for w in warns:
        print("WARNING:", w)
    if errors:
        for e in errors:
            print("ERROR:", e)
        print("NOT OK - fix before uploading (rejected files don't use an upload, but waste a 15-min cycle)")
        sys.exit(1)
    print("OK - valid submission")

    if a.log is not None:
        run_json = p.parent / "run.json"
        meta = json.load(open(run_json)) if run_json.exists() else {}
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True).stdout)
        log = Path("out/uploads.csv")
        new = not log.exists()
        with open(log, "a") as f:
            if new:
                f.write("time,file,public_score,oof_f1,git_commit,dirty,sha256\n")
            f.write(f"{time.strftime('%Y-%m-%d %H:%M')},{p},{a.log},{meta.get('f1_tuned', '')},{commit},{dirty},{sha}\n")
        print(f"logged to {log}. Uploads so far:")
        print(pd.read_csv(log).to_string(index=False))
        if dirty:
            print("WARNING: src/ has uncommitted changes - commit now so this upload can be reproduced")


if __name__ == "__main__":
    main()
