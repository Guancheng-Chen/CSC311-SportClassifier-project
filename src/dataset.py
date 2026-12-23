"""dataset.py -- the single place that loads the data, so all three models use exactly the same rows."""

import os

import pandas as pd

from . import features

DATA_DIR = "data"


def no_answers(df):
    """Rows whose 12 answers are all missing (Q5(c)): they carry no information, so they are left
    out of every training part, but every such row is still predicted."""
    questions = [c for c in df.columns if c not in (features.LABEL_COL, features.ID_COL)]
    return df[questions].isna().all(axis=1)


def load_split(name):
    """name ∈ {'train', 'valid', 'test'}"""
    if name == "test":
        # Reading the test split must be a deliberate act
        if os.environ.get("CSC311_UNSEAL_TEST") != "yes":
            raise RuntimeError(
                "You are reading the held-out test split.\n"
                "If this really is the final evaluation, "
                "run with CSC311_UNSEAL_TEST=yes."
            )
    df = pd.read_csv(os.path.join(DATA_DIR, f"{name}.csv"))

    # Cleaning that drops rows happens only here, never in clean_raw(): pred.py also
    # goes through clean_raw, and one dropped row would misalign every later prediction.
    n0 = len(df)
    df = df[df[features.LABEL_COL].notna()]      # rows without a label can be neither trained on nor scored
    if name == "train":
        df = df.drop_duplicates()                # keep one copy of identical training rows
        df = df[~no_answers(df)]
    if len(df) != n0:
        print(f"[dataset] {name}: dropped {n0 - len(df)} rows (unlabelled, duplicated or all 12 answers missing)")
    return df.reset_index(drop=True)


def load_xy(name, params=None):
    """Return (X, y), or (X, y, params) when params is None (fitting on the training split)."""
    df = load_split(name)
    y = features.build_labels(df)
    if params is None:
        X, params = features.build_features(df)
        return X, y, params
    return features.build_features(df, params), y
