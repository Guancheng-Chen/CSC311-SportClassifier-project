"""cv.py -- the cross-validation folds shared by all models.

Two rules; breaking either one makes the CV score optimistic:

1. Folds are grouped by student id.
   Each student answered once for each sport. Splitting by row would spread one
   person's rows over training and validation folds, and a model could score well by
   recognising the student's answering habits (template appendix, Validation).

2. Feature parameters are fitted on the training part of each fold only.
   Vocabularies, medians, means and standard deviations are learned from data.
   Fitting them on the whole training split before splitting would let the
   validation fold take part, so every fold rebuilds the features from the raw rows.

Uses only NumPy and pandas, like features.py.
"""

import numpy as np
import pandas as pd

from . import features


def grouped_folds(ids, n_folds=5, seed=311):
    """Indices of K folds grouped by id: all rows of an id fall in the same fold.

    No stratification by label is needed: every id has exactly one row per class,
    so every fold keeps the three classes at 1:1:1.
    """
    ids = np.asarray(ids)
    uniq = np.array(sorted(pd.unique(ids)))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    fold_of = {g: i % n_folds for i, g in enumerate(uniq)}
    fold = np.array([fold_of[g] for g in ids])
    return [(np.where(fold != k)[0], np.where(fold == k)[0]) for k in range(n_folds)]


def cv_folds(df, n_folds=5, seed=311, with_groups=False):
    """Raw DataFrame -> [(Xtr, ytr, Xva, yva), ...], with features fitted on each fold's training part.

    With with_groups=True each fold also carries the student ids of its training rows,
    (Xtr, ytr, Xva, yva, gtr), for models whose early stopping needs them (src/early_stopping.py).
    The folds are built once and returned as a list, so a grid search reuses them for every setting.
    """
    folds = []
    ids = df[features.ID_COL].to_numpy()
    for tr, va in grouped_folds(ids, n_folds, seed):
        d_tr, d_va = df.iloc[tr], df.iloc[va]
        Xtr, params = features.build_features(d_tr)
        Xva = features.build_features(d_va, params)
        fold = (Xtr, features.build_labels(d_tr), Xva, features.build_labels(d_va))
        folds.append(fold + (ids[tr],) if with_groups else fold)
    return folds
