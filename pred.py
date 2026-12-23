"""
pred.py -- the prediction code of the submission (repository version).

    from pred import predict_all
    predict_all("test.csv")          # -> ["Soccer", "Baseball", ...], one prediction per row

Course rules: Python 3.10+; imports only the standard library, NumPy and pandas; no network;
about 60 predictions within one minute; all submitted files together at most 10 MB.

Here it reads src/features.py, src/clean.py and params/final_model.npz (written by
src/final_model.py). The file uploaded to MarkUs is a single self-contained pred.py that
scripts/build_pred.py builds from these files: the same code, with the parameters embedded.

How it works
    1. read the CSV;
    2. build the features with features.py and the parameters learned in training (never refitted);
    3. the final model, a stacked ensemble, predicts in NumPy:
         text columns          -> softmax regression
         multi-select columns  -> softmax regression
         numeric columns       -> gradient-boosted regression trees
         combiner              -> softmax regression on the three models' class probabilities;
    4. return the most probable sport for every row.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

if os.path.exists(os.path.join(HERE, "features.py")):    # a flat folder with the files side by side (tests)
    import features
else:                                                     # the repository: src/features.py
    from src import features


def _default_params_path():
    for path in (os.path.join(HERE, "final_model.npz"), os.path.join(HERE, "params", "final_model.npz")):
        if os.path.exists(path):
            return path
    return os.path.join(HERE, "params", "final_model.npz")


PARAMS_PATH = _default_params_path()
_CACHE = {}


def _bundle_from_npz(z):
    """The contents of the parameter file: model kind, feature parameters, class names, model
    settings, and the weight arrays."""
    meta = ("model_kind", "feature_params_json", "classes_json", "extra_json")
    return {
        "model_kind": str(z["model_kind"]),
        "feature_params": json.loads(str(z["feature_params_json"])),
        "classes": json.loads(str(z["classes_json"])),
        "extra": json.loads(str(z["extra_json"])),
        "arrays": {k: z[k] for k in z.files if k not in meta},
    }


def _load():
    """Read the parameter file once; later calls reuse it."""
    if "bundle" not in _CACHE:
        z = np.load(PARAMS_PATH, allow_pickle=False)
        _CACHE["bundle"] = _bundle_from_npz(z)
    return _CACHE["bundle"]


# ---- Models ------------------------------------------------------------------
def _softmax(Z):
    """Row-wise softmax, shifted by the row maximum for numerical stability."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def _proba_softmax_regression(X, A, prefix):
    """P(class | x) = softmax(W x + b) on the model's own columns."""
    Xc = X[:, A[f"{prefix}_cols"]]
    # np.dot rather than @ throughout: the same BLAS call and the same numbers, but NumPy 2.2 on
    # Apple silicon prints false "overflow encountered in matmul" warnings for @.
    return _softmax(np.dot(Xc, A[f"{prefix}_W"].T) + A[f"{prefix}_b"])


def _tree_leaf_values(Xc, A, prefix):
    """The value of the leaf that each row reaches in each tree (rows x trees).

    All trees are walked at once: `node` holds, for every row and tree, the current node; each step
    moves the rows still at a split node to the left child if feature <= threshold, else to the right.
    """
    left, right = A[f"{prefix}_left"], A[f"{prefix}_right"]
    feat, thr, val = A[f"{prefix}_feature"], A[f"{prefix}_threshold"], A[f"{prefix}_value"]
    rows = np.arange(Xc.shape[0])[:, None]
    node = np.tile(A[f"{prefix}_roots"], (Xc.shape[0], 1))
    for _ in range(int(A[f"{prefix}_max_depth"])):
        at_split = left[node] != -1
        if not at_split.any():
            break
        go_left = Xc[rows, feat[node]] <= thr[node]
        node = np.where(at_split, np.where(go_left, left[node], right[node]), node)
    return val[node]


def _class_scores(leaf_values, A, prefix):
    """Raw score of class k = prior score + learning rate x (sum of the leaf values of the trees
    that belong to class k)."""
    tree_class = A[f"{prefix}_tree_class"]
    per_class = np.zeros((len(tree_class), A[f"{prefix}_init"].shape[0]))
    per_class[np.arange(len(tree_class)), tree_class] = 1.0      # which class's score each tree adds to
    return A[f"{prefix}_init"] + A[f"{prefix}_learning_rate"] * np.dot(leaf_values, per_class)


def _proba_boosting(X, A, prefix):
    """Gradient boosting: probabilities = softmax of the raw class scores. As in scikit-learn,
    features are compared with the tree thresholds as 32-bit floats."""
    Xc = X[:, A[f"{prefix}_cols"]].astype(np.float32)
    return _softmax(_class_scores(_tree_leaf_values(Xc, A, prefix), A, prefix))


def _proba_stacked_ensemble(X, A, extra):
    """Each base model's class probabilities side by side, combined by the softmax regression on top."""
    base = {"softmax": _proba_softmax_regression, "boosting": _proba_boosting}
    P = np.hstack([base[b["family"]](X, A, b["prefix"]) for b in extra["bases"]])
    return _softmax(np.dot(P, A["meta_W"].T) + A["meta_b"])


def _proba_logreg(X, A):
    """A single softmax regression on all features (used by the tests)."""
    return _softmax(np.dot(X, A["W"].T) + A["b"])


# ---- Interface ----------------------------------------------------------------
def _predict_proba(X, bundle):
    """Class probabilities of the model stored in the parameter file."""
    kind, A = bundle["model_kind"], bundle["arrays"]
    if kind == "stacked_ensemble":
        P = _proba_stacked_ensemble(X, A, bundle["extra"])
    elif kind == "logreg":
        P = _proba_logreg(X, A)
    else:
        raise ValueError(f"Unknown model kind in {PARAMS_PATH}: {kind}")
    return P


def predict_all(filename):
    """Predict the sport for every row of the CSV file `filename`.

    Returns a list with one string per row, each "Baseball", "Basketball" or "Soccer".
    """
    bundle = _load()
    # build_features checks the feature version and the column names, and raises an error
    # rather than returning predictions built from mismatched features
    X = features.build_features(pd.read_csv(filename), bundle["feature_params"])
    P = _predict_proba(X, bundle)
    return [bundle["classes"][k] for k in P.argmax(axis=1)]


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "data", "valid.csv")
    preds = predict_all(path)
    print(f"{len(preds)} predictions; the first 10: {preds[:10]}")
