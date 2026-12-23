"""early_stopping.py -- early stopping on a held-out share of *students*, not of rows.

scikit-learn's built-in early stopping (GradientBoostingClassifier(validation_fraction=...,
n_iter_no_change=...) and MLPClassifier(early_stopping=True)) holds out a random share of
rows. Each student answered once for each sport, so a row-level hold-out puts some of a
student's answers in the fitting data and the others in the stopping data, and the stopping
point becomes optimistic. Here the held-out share is drawn by student id, like every other
split in the project. The model is fitted on the other students only. Training stops once the
held-out score has not improved by more than tol on the best so far for `patience` stages
(epochs), and the best stage count (weights) is kept; scikit-learn instead keeps every stage
fitted before it stops.

Both classes take the student ids at fit time: model.fit(X, y, groups=ids).
Uses scikit-learn, so it is for training only; pred.py never imports it.
"""

import copy

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier


def grouped_holdout(groups, fraction=0.1, seed=311):
    """Row indices (fit, stop): the stopping set is a random `fraction` of the students."""
    groups = np.asarray(groups)
    students = np.array(sorted(pd.unique(groups)))
    rng = np.random.default_rng(seed)
    rng.shuffle(students)
    n_stop = max(1, int(round(fraction * len(students))))
    is_stop = np.isin(groups, students[:n_stop])
    return np.where(~is_stop)[0], np.where(is_stop)[0]


def _log_loss_from_raw(raw, code):
    """Mean cross-entropy of the true classes (indices `code`) given raw boosting scores:
    softmax for 3+ classes, sigmoid for 2, probabilities clipped at machine epsilon as in
    sklearn.metrics.log_loss."""
    if raw.ndim == 1:
        p1 = 1.0 / (1.0 + np.exp(-raw))
        P = np.column_stack([1.0 - p1, p1])
    else:
        Z = np.exp(raw - raw.max(axis=1, keepdims=True))
        P = Z / Z.sum(axis=1, keepdims=True)
    eps = np.finfo(P.dtype).eps
    return float(-np.log(np.clip(P[np.arange(len(code)), code], eps, 1 - eps)).mean())


def _stop_point(scores, patience, tol, higher_is_better):
    """(index of the best score, whether `patience` steps have passed without an improvement larger than tol)."""
    best_i, best, since = 0, scores[0], 0
    for i, s in enumerate(scores[1:], start=1):
        better = s > best + tol if higher_is_better else s < best - tol
        if better:
            best_i, best, since = i, s, 0
        else:
            since += 1
            if since >= patience:
                return best_i, True
    return best_i, False


class GroupedEarlyStoppingGB:
    """Gradient boosting whose number of stages is chosen on held-out students
    (a share `stop_fraction` of them, 10% by default).

    Fits stages on the other students and stops once the multinomial deviance on the held-out
    students has not improved by more than tol for `patience` stages; keeps the best stage count.
    """
    needs_groups = True

    def __init__(self, max_depth=2, learning_rate=0.1, min_samples_leaf=1, max_stages=500,
                 patience=20, stop_fraction=0.1, tol=1e-4, random_state=311):
        self.max_depth, self.learning_rate, self.min_samples_leaf = max_depth, learning_rate, min_samples_leaf
        self.max_stages, self.patience, self.stop_fraction = max_stages, patience, stop_fraction
        self.tol, self.random_state = tol, random_state

    def _booster(self, n_stages, warm_start=False):
        return GradientBoostingClassifier(n_estimators=n_stages, max_depth=self.max_depth,
                                          learning_rate=self.learning_rate,
                                          min_samples_leaf=self.min_samples_leaf,
                                          random_state=self.random_state, warm_start=warm_start)

    def fit(self, X, y, groups):
        fit, stop = grouped_holdout(groups, self.stop_fraction, self.random_state)
        Xs = X[stop]
        model, n, losses, raw = self._booster(0, warm_start=True), 0, [], None
        while n < self.max_stages:                     # add stages in chunks, check after each chunk
            n_prev, n = n, min(n + 25, self.max_stages)
            model.set_params(n_estimators=n).fit(X[fit], y[fit])
            # Score only the new stages: the raw scores of the held-out students are carried over
            # from the previous chunk and each new stage adds learning_rate * its trees' output,
            # exactly as GradientBoostingClassifier does. (Rescoring every stage after every chunk
            # costs time quadratic in the number of stages.)
            if raw is None:
                code = np.searchsorted(model.classes_, y[stop])
                staged = list(model.staged_decision_function(Xs))
                raw = staged[-1]
            else:
                staged = []
                for i in range(n_prev, n):
                    step = np.column_stack([t.predict(Xs) for t in model.estimators_[i]])
                    raw = raw + self.learning_rate * (step[:, 0] if raw.ndim == 1 else step)
                    staged.append(raw)
            losses += [_log_loss_from_raw(r, code) for r in staged]
            best_i, stopped = _stop_point(losses, self.patience, self.tol, higher_is_better=False)
            if stopped:
                break
        self.n_stages_ = best_i + 1
        # boosting is deterministic here, so refitting with the best stage count gives the same first stages
        self.model_ = self._booster(self.n_stages_).fit(X[fit], y[fit])
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)


class GroupedEarlyStoppingMLP:
    """MLP trained epoch by epoch on the students not held out; stops once the accuracy on the
    held-out students (a share `stop_fraction` of them, 10% by default) has not improved by more
    than tol for `patience` epochs, and restores the best weights.

    Any other keyword (hidden_layer_sizes, alpha, learning_rate_init, activation, solver, ...)
    is passed to MLPClassifier; max_iter is the maximum number of epochs.
    """
    needs_groups = True

    def __init__(self, max_iter=1000, patience=20, stop_fraction=0.1, tol=1e-4, random_state=311, **mlp_params):
        self.max_iter, self.patience, self.stop_fraction = max_iter, patience, stop_fraction
        self.tol, self.random_state, self.mlp_params = tol, random_state, mlp_params

    def fit(self, X, y, groups):
        fit, stop = grouped_holdout(groups, self.stop_fraction, self.random_state)
        model = MLPClassifier(random_state=self.random_state, **self.mlp_params)
        classes = np.unique(y)
        best, best_weights, best_epoch, since = None, None, 0, 0
        for epoch in range(1, self.max_iter + 1):
            model.partial_fit(X[fit], y[fit], classes=classes)       # one epoch; the optimiser state carries over
            score = (model.predict(X[stop]) == y[stop]).mean()
            if best is None or score > best + self.tol:
                best, best_epoch, since = score, epoch, 0
                best_weights = (copy.deepcopy(model.coefs_), copy.deepcopy(model.intercepts_))
            else:
                since += 1
                if since >= self.patience:
                    break
        model.coefs_, model.intercepts_ = best_weights
        self.n_epochs_, self.model_, self.classes_ = best_epoch, model, model.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.model_.predict(X)
