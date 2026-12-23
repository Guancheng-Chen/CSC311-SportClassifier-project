"""
Check the two rules of cross-validation (src/cv.py):
    1. grouped by id: no student is in both the training and the validation part of a fold
    2. feature parameters are fitted on the training part only: no validation student takes part
       in fitting build_features

    python -m tests.test_cv

Uses a small in-memory table only; reads and writes no files.
"""
import numpy as np
import pandas as pd

from src import cv, features

SCHEMA = {
    "NUMERIC_COLS": ["num"], "LIKERT_COLS": [], "PRICE_COLS": [], "CATEGORICAL_COLS": [],
    "MULTISELECT_COLS": [], "TEXT_COLS": ["text"], "TEXT_MISSING_INDICATOR_COLS": [],
    "LABEL_COL": "label", "ID_COL": "id",
    "CLASSES": ["baseball", "basketball", "soccer"],
}
WORDS = {"baseball": "peanuts hot dog", "basketball": "popcorn nachos",
         "soccer": "beer chips"}


def toy(n_students=40, seed=0):
    """One row per class for each student. Every row's text contains a word s<id> that only this
    student uses, three times in all, which reaches MIN_DOC_FREQ: if a validation student took
    part in fitting, the word would enter the vocabulary, which is exactly the leak checked here."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame([
        {"id": sid, "num": float(rng.normal()), "text": f"{w} s{sid}", "label": sport}
        for sid in range(n_students) for sport, w in WORDS.items()
    ])


def main():
    saved = {k: getattr(features, k) for k in SCHEMA}
    real_build = features.build_features
    try:
        for k, v in SCHEMA.items():
            setattr(features, k, v)
        df = toy()

        # ---- rule 1: grouped by id ----
        folds = cv.grouped_folds(df["id"].to_numpy(), n_folds=5, seed=311)
        seen = np.zeros(len(df), dtype=int)
        for tr, va in folds:
            ids_tr, ids_va = set(df["id"].iloc[tr]), set(df["id"].iloc[va])
            assert not ids_tr & ids_va, f"ids in both the training and the validation part: {ids_tr & ids_va}"
            counts = df["label"].iloc[va].value_counts()
            assert counts.nunique() == 1, f"validation fold not balanced: {counts.to_dict()}"
            seen[va] += 1
        assert (seen == 1).all(), "a row is in no validation fold, or in more than one"
        print("  grouped by id: ok (every row in exactly one validation fold; no id on both sides)")

        # ---- rule 2: feature parameters fitted on the training part only ----
        fitted_on = []

        def spy(d, params=None):
            if params is None:
                fitted_on.append(set(d["id"]))
            return real_build(d, params)

        features.build_features = spy
        out = cv.cv_folds(df, n_folds=5, seed=311)
        assert len(out) == 5 and len(fitted_on) == 5
        for (tr, va), fit_ids, (Xtr, ytr, Xva, yva) in zip(folds, fitted_on, out):
            assert fit_ids == set(df["id"].iloc[tr]), "features were not fitted on this fold's training part"
            assert not fit_ids & set(df["id"].iloc[va]), "a validation student took part in fitting the features"
            assert Xtr.shape[1] == Xva.shape[1]
            assert len(Xtr) == len(ytr) == len(tr) and len(Xva) == len(yva) == len(va)
        print("  features fitted per fold: ok (no validation student took part)")
    finally:
        features.build_features = real_build
        for k, v in saved.items():
            setattr(features, k, v)

    print("\nCross-validation tests passed.")


if __name__ == "__main__":
    main()
