"""
final_model.py -- train the final model (the stacked ensemble chosen in src/results/r1_validation_comparison)
and export its parameters for pred.py.

    python -m src.final_model                  # train on train + valid, write params/final_model.npz
    python -m src.final_model --train-only     # train on train only (used by the tests to check pred.py)

The model (experiments/m5b_ensemble.json):
    text columns          -> softmax regression
    multi-select columns  -> softmax regression
    numeric columns       -> gradient boosting (early stopping on held-out students)
    combiner              -> softmax regression on the three base models' class probabilities,
                             trained on out-of-fold probabilities (grouped 5-fold split by student)

Training uses scikit-learn; pred.py reimplements the prediction in NumPy from the exported arrays.
Rows whose 12 answers are all missing are left out of training (training_rows).
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src import dataset, features
from src.bundle import save_bundle
from src.cv import grouped_folds
from src.methodology.tuning import N_CLASSES, column_groups, fit, make_model

ROOT = Path(__file__).resolve().parents[1]
ENSEMBLE_JSON = ROOT / "experiments" / "m5b_ensemble.json"
PARAMS_PATH = ROOT / "params" / "final_model.npz"
INNER_FOLDS, INNER_SEED = 5, 7          # the inner split of m5b (tuning.inner_oof_probs)


def load_spec():
    """The base models and the combiner chosen in m5b."""
    ens = json.loads(ENSEMBLE_JSON.read_text())
    bases = {g: (b["family"], b["params"]) for g, b in ens["bases"].items()}
    combiner = ens["combiner"]
    if not combiner.startswith("stacking C="):
        raise ValueError(f"export supports the stacking combiner only, not {combiner!r}")
    return bases, float(combiner.split("C=")[1])


def fit_bases(df, bases):
    """Features fitted on df and each group's base model fitted on its columns.
    Returns (feature params, {group: (columns, fitted model)})."""
    X, fparams = features.build_features(df)
    y, g = features.build_labels(df), df[features.ID_COL].to_numpy()
    groups = column_groups(fparams["feature_names"])
    models = {}
    for grp, (family, params) in bases.items():
        cols = groups[grp]
        models[grp] = (cols, fit(make_model(family, params, fparams["feature_names"], cols), X[:, cols], y, g))
    return fparams, models


def base_probs(X, models):
    """The base models' class probabilities side by side, groups in the order of `models`."""
    return np.hstack([m.predict_proba(X[:, cols]) for cols, m in models.values()])


def oof_probs(df, bases):
    """Out-of-fold base-model probabilities on df: grouped 5-fold split by student; on each inner
    split the features and the base models are refitted on the inner training part only."""
    ids = df[features.ID_COL].to_numpy()
    out = np.zeros((len(df), N_CLASSES * len(bases)))
    for itr, iva in grouped_folds(ids, INNER_FOLDS, INNER_SEED):
        fparams, models = fit_bases(df.iloc[itr], bases)
        out[iva] = base_probs(features.build_features(df.iloc[iva], fparams), models)
    return out


def train(df):
    """The whole ensemble trained on df (rows with no answers already removed)."""
    bases, C = load_spec()
    fparams, models = fit_bases(df, bases)
    meta = LogisticRegression(C=C, max_iter=5000).fit(oof_probs(df, bases), features.build_labels(df))
    return {"feature_params": fparams, "models": models, "meta": meta, "bases": bases, "C": C}


def predict_proba(ens, df):
    """scikit-learn prediction of the trained ensemble (the reference pred.py must match)."""
    X = features.build_features(df, ens["feature_params"])
    return ens["meta"].predict_proba(base_probs(X, ens["models"]))


# ---- Export ------------------------------------------------------------------
def _softmax_arrays(prefix, cols, model):
    return {f"{prefix}_cols": np.asarray(cols, dtype=np.int64), f"{prefix}_W": model.coef_, f"{prefix}_b": model.intercept_}


def _boosting_arrays(prefix, cols, model):
    """Every regression tree of a fitted GradientBoostingClassifier, concatenated node by node.
    Child indices are global (offset by the tree's first node); leaves have child -1.
    tree_class says which class's raw score each tree adds to."""
    gb = model.model_                                   # GroupedEarlyStoppingGB -> GradientBoostingClassifier
    left, right, feat, thr, val, roots, klass = [], [], [], [], [], [], []
    offset = 0
    for stage in gb.estimators_:
        for k, est in enumerate(stage):
            t = est.tree_
            roots.append(offset)
            klass.append(k)
            left.append(np.where(t.children_left == -1, -1, t.children_left + offset))
            right.append(np.where(t.children_right == -1, -1, t.children_right + offset))
            feat.append(np.where(t.feature < 0, 0, t.feature))      # leaves: any valid column, never used
            thr.append(t.threshold)
            val.append(t.value[:, 0, 0])
            offset += t.node_count
    init = gb._raw_predict_init(np.zeros((1, len(cols))))[0]        # the prior's raw scores (same for every row)
    return {f"{prefix}_cols": np.asarray(cols, dtype=np.int64),
            f"{prefix}_left": np.concatenate(left).astype(np.int32), f"{prefix}_right": np.concatenate(right).astype(np.int32),
            f"{prefix}_feature": np.concatenate(feat).astype(np.int32), f"{prefix}_threshold": np.concatenate(thr),
            f"{prefix}_value": np.concatenate(val), f"{prefix}_roots": np.asarray(roots, dtype=np.int32),
            f"{prefix}_tree_class": np.asarray(klass, dtype=np.int8), f"{prefix}_init": init,
            f"{prefix}_learning_rate": np.asarray(gb.learning_rate, dtype=float),
            f"{prefix}_max_depth": np.asarray(int(gb.max_depth), dtype=np.int64)}


def export(ens, path=PARAMS_PATH):
    """Write the feature parameters and every base model's and the combiner's arrays to one .npz."""
    arrays, order = {}, []
    for j, (grp, (cols, model)) in enumerate(ens["models"].items()):
        family = ens["bases"][grp][0]
        prefix = f"base{j}"
        if family == "softmax":
            arrays.update(_softmax_arrays(prefix, cols, model))
        elif family == "boosting":
            arrays.update(_boosting_arrays(prefix, cols, model))
        else:
            raise ValueError(f"export does not support base family {family!r}")
        order.append({"group": grp, "family": family, "prefix": prefix})
    arrays.update({"meta_W": ens["meta"].coef_, "meta_b": ens["meta"].intercept_})
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_bundle(path, "stacked_ensemble", ens["feature_params"], arrays,
                extra={"bases": order, "combiner_C": ens["C"]})


def training_rows(train_only=False):
    """The final training data: train (+ valid), without the rows that have no answers, as in
    every training part of the tuning. (load_split removes them from train only, since the
    validation split is also scored, and every row must be predicted.)"""
    parts = [dataset.load_split("train")] + ([] if train_only else [dataset.load_split("valid")])
    df = pd.concat(parts, ignore_index=True)
    return df[~dataset.no_answers(df)].reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--train-only", action="store_true", help="train on the training split only")
    ap.add_argument("--out", default=str(PARAMS_PATH), help="where to write the parameter file")
    args = ap.parse_args()
    df = training_rows(args.train_only)
    print(f"training on {len(df)} rows from {df[features.ID_COL].nunique()} students")
    ens = train(df)
    export(ens, args.out)


if __name__ == "__main__":
    import os
    os.chdir(ROOT)                      # src/dataset.py reads data/ relative to the repository root
    main()
