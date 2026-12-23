"""
Model 3: multilayer perceptron

    python -m models.mlp.train --search
    python -m models.mlp.train --export

Trained with scikit-learn's MLPClassifier; the weights and biases of every layer are exported
and pred.py implements the forward pass in NumPy (ReLU hidden layers, softmax output).

Early stopping holds out 15% of the *students* of each training fold, not 15% of the rows
(src/early_stopping.py), so one student's answers never sit in both the fitting and the
stopping data.
"""

import argparse
import itertools
import json

import numpy as np

from src import cv, dataset, features, metrics
from src.bundle import save_bundle
from src.early_stopping import GroupedEarlyStoppingMLP
from src.experiment_log import log

WHO = "Peter Luo"   # who ran the experiment, logged in experiments.csv

GRID = {
    "hidden_layer_sizes": [(32,), (64,), (64, 32)],
    "alpha": [1e-4, 1e-3, 1e-2, 1e-1],      # L2 penalty
    "learning_rate_init": [1e-3, 3e-3],
}
FIXED = {
    "activation": "relu",
    "solver": "adam",
}
MAX_EPOCHS = 500
PATIENCE = 15          # epochs without improvement on the held-out students before stopping
STOP_FRACTION = 0.15   # share of the training fold's students held out for early stopping (never valid/test)
N_FOLDS = 5


def make_model(cfg, seed=311):
    return GroupedEarlyStoppingMLP(max_iter=MAX_EPOCHS, patience=PATIENCE, stop_fraction=STOP_FRACTION,
                                   random_state=seed, **FIXED, **cfg)


def cv_score(folds, cfg, seed=311):
    """K-fold cross-validation grouped by student id (see src/cv.py)."""
    scores = []
    for Xtr, ytr, Xva, yva, gtr in folds:
        m = make_model(cfg, seed).fit(Xtr, ytr, groups=gtr)
        scores.append(metrics.macro_f1(yva, m.predict(Xva), len(features.CLASSES)))
    return float(np.mean(scores)), float(np.std(scores))


def search():
    folds = cv.cv_folds(dataset.load_split("train"), N_FOLDS, with_groups=True)
    keys = list(GRID)
    best = None
    for combo in itertools.product(*[GRID[k] for k in keys]):
        cfg = dict(zip(keys, combo))
        mean, std = cv_score(folds, cfg)
        print(f"{json.dumps(cfg, default=str, sort_keys=True)}  "
              f"macro-F1 = {mean:.4f} ± {std:.4f}")
        log(who=WHO, model="mlp", config={k: str(v) for k, v in cfg.items()},
            split=f"cv{N_FOLDS}", metrics={"macro_f1": mean}, notes=f"std={std:.4f}")
        if best is None or mean > best[1]:
            best = (cfg, mean)
    print(f"\nBest: {best[0]}  macro-F1 = {best[1]:.4f}")
    return best[0]


def export(cfg, out="params/final_model.npz"):
    X, y, params = dataset.load_xy("train")
    groups = dataset.load_split("train")[features.ID_COL].to_numpy()   # same rows, same order as X
    Xv, yv = dataset.load_xy("valid", params)
    m = make_model(cfg).fit(X, y, groups=groups)
    s = metrics.summary(yv, m.predict(Xv), len(features.CLASSES), features.CLASSES)
    print(metrics.pretty(s, features.CLASSES))
    log(who=WHO, model="mlp", config={k: str(v) for k, v in cfg.items()},
        split="valid", metrics=s, notes="holdout")

    net = m.model_
    arrays = {"n_layers": np.array(len(net.coefs_), dtype=np.int32)}
    for i, (W, b) in enumerate(zip(net.coefs_, net.intercepts_)):
        arrays[f"W{i}"] = W.astype(np.float32)
        arrays[f"b{i}"] = b.astype(np.float32)
    save_bundle(out, "mlp", params, arrays=arrays,
                extra={"config": {k: str(v) for k, v in cfg.items()},
                       "activation": FIXED["activation"]})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--search", action="store_true")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--config", type=str, default=None)
    a = ap.parse_args()
    cfg = json.loads(a.config) if a.config else None
    if a.search or cfg is None:
        cfg = search()
    if a.export:
        export(cfg)
