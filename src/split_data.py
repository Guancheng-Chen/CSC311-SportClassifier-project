"""
split_data.py -- split the data and set the test split aside

Run once, as soon as the data are released. Afterwards data/test.csv is not
read by any exploration or tuning code until the final evaluation.

    python -m src.split_data data/raw_survey.csv

It does three things:
    1. splits the rows into train / valid / test (70 / 15 / 15) grouped by student id,
       with a fixed random seed
    2. writes data/split_manifest.json with the seed, the ratios, the counts per class
       and the SHA-256 digest of every file
    3. refuses to overwrite an existing test.csv, so the split cannot be redrawn by accident

Why the SHA-256 digests: recomputing the digest of test.csv at the final evaluation
and finding the recorded value shows that the file has not changed since the split.
"""

import argparse
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

from . import features

SEED = 311                      # fixed; do not change
RATIOS = (0.70, 0.15, 0.15)     # train / valid / test
OUT_DIR = "data"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def grouped_split(df, id_col, ratios, seed):
    """Split by id: all rows of a student go to the same subset.

    Each student answered once for each of the three sports. Splitting by row would
    put the same person's answering habits in both train and test and inflate the
    test score (template appendix, Data Splitting question 2).

    No stratification by label is needed: every id has exactly one row per class,
    so splitting by id keeps the three classes at 1:1:1.
    """
    ids = np.array(sorted(df[id_col].unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_tr = int(round(n * ratios[0]))
    n_va = int(round(n * ratios[1]))
    id_sets = (set(ids[:n_tr]), set(ids[n_tr:n_tr + n_va]), set(ids[n_tr + n_va:]))

    parts = []
    for id_set in id_sets:
        idx = np.array(df.index[df[id_col].isin(id_set)], copy=True)
        rng.shuffle(idx)
        parts.append(df.loc[idx])
    return tuple(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_csv", help="the raw CSV released by the course")
    ap.add_argument("--force-resplit", action="store_true",
                    help="overwrite an existing test.csv (only if you really mean to)")
    args = ap.parse_args()

    test_path = os.path.join(OUT_DIR, "test.csv")
    if os.path.exists(test_path) and not args.force_resplit:
        print("=" * 70)
        print("data/test.csv already exists; refusing to split again.")
        print("Once the test split is set aside it must not be redrawn.")
        print("If you really need to, pass --force-resplit and tell the team why.")
        print("=" * 70)
        sys.exit(1)

    df = pd.read_csv(args.raw_csv)
    label_col, id_col = features.LABEL_COL, features.ID_COL
    for col, name in [(label_col, "LABEL_COL"), (id_col, "ID_COL")]:
        if col not in df.columns:
            sys.exit(f"Column {col!r} is not in the raw data; "
                     f"set features.{name} correctly first. Columns: {list(df.columns)}")

    tr, va, te = grouped_split(df, id_col, RATIOS, SEED)
    splits = [("train", tr), ("valid", va), ("test", te)]
    # Safeguard: no id may appear in two subsets
    for (a, pa), (b, pb) in [(splits[0], splits[1]), (splits[0], splits[2]),
                             (splits[1], splits[2])]:
        shared = set(pa[id_col]) & set(pb[id_col])
        assert not shared, f"{a} and {b} share ids: {sorted(shared)[:10]}"
    os.makedirs(OUT_DIR, exist_ok=True)
    for name, part in splits:
        part.to_csv(os.path.join(OUT_DIR, f"{name}.csv"), index=False)

    manifest = {
        "seed": SEED,
        "ratios": {"train": RATIOS[0], "valid": RATIOS[1], "test": RATIOS[2]},
        "grouped_by": id_col,
        "source_csv": os.path.basename(args.raw_csv),
        "source_sha256": sha256(args.raw_csv),
        "counts": {name: int(len(part)) for name, part in splits},
        "id_counts": {name: int(part[id_col].nunique()) for name, part in splits},
        "class_counts": {
            name: {str(k): int(v) for k, v in part[label_col].value_counts().items()}
            for name, part in splits
        },
        "sha256": {name: sha256(os.path.join(OUT_DIR, f"{name}.csv"))
                   for name in ("train", "valid", "test")},
    }
    with open(os.path.join(OUT_DIR, "split_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    print("\n" + "=" * 70)
    print("data/test.csv is set aside: do not read it before the final evaluation.")
    print("That includes plotting it, tuning on it, or using it to decide which outliers to remove.")
    print("=" * 70)


if __name__ == "__main__":
    main()
