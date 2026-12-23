"""tuning.py -- code shared by the final grid search (m5a) and the tuned ensemble (m5b).

Both notebooks run

    from src.methodology.tuning import *

It provides
    - the training split, its labels and student ids (data/train.csv only)
    - FOLDS: the 15 folds of M3(a) (grouped 5-fold x 3 repeats, seed 311), the same folds as
      src/methodology/common.make_folds
    - fold_data(min_df): the features of every fold, built with src/features.py (the code that
      pred.py runs), every parameter fitted on the training part of the fold only
    - column_groups(names): the column indices of each feature group (text / multi-select /
      numeric with missing indicators)
    - MixedNB: naive Bayes with one likelihood per feature type
    - make_model(family, params, names, cols): a fresh, unfitted model
    - grid_search(...): every setting of a grid on every fold, run in parallel
    - summarise(...) and one_se_pick(...): mean, SD and SE per setting, and the
      one-standard-error rule
    - inner_oof_probs(...): out-of-fold probabilities inside a training fold, for stacking

Reads data/train.csv only. The validation split is used once, after tuning, and the test split
is held out.
"""

import contextlib
import itertools
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.naive_bayes import BernoulliNB, GaussianNB, MultinomialNB

from src import features
from src.cv import grouped_folds
from src.early_stopping import GroupedEarlyStoppingGB
from src.experiment_log import save_result  # noqa: F401  (used by the notebooks)


ROOT = Path(__file__).resolve().parents[2]
SEED = 311
OUT = ROOT / "experiments"                 # tuned settings and fold-by-fold scores are saved here
FIGS = ROOT / "docs" / "figs"
OUT.mkdir(exist_ok=True)
FIGS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(ROOT / "data" / "train.csv")       # training split only
y = features.build_labels(df)                       # class indices 0/1/2 in the order of features.CLASSES
ids = df[features.ID_COL].to_numpy()
# Rows with all 12 answers missing carry no information and are dropped from every training part
# (Q5(c); the same rule as src/dataset.load_split). They stay in validation parts, since a model
# must predict every row it is given. In train.csv these are 7 rows from 3 students.
_QUESTIONS = [c for c in df.columns if c not in (features.LABEL_COL, features.ID_COL)]
NO_ANSWERS = df[_QUESTIONS].isna().all(axis=1).to_numpy()
CLASSES = list(features.CLASSES)
N_CLASSES = len(CLASSES)
# Maximum number of boosting stages. The proposal said 500, but with learning rates 0.01 and 0.03
# most fits reached 500 before early stopping triggered (m5a, first run), so the cap, not early
# stopping, set the number of stages. At 2000 the picked setting (learning rate 0.01) still
# reached the cap in 4 of 15 folds, so the cap is 5000.
MAX_STAGES = 5000

# Grids shared by m5a (all features) and m5b (one feature group). Each started as the proposal's
# grid and was extended wherever a best setting sat on its edge (M4(b)):
#   - boosting depth 1-4 -> 1-6 and learning rate 0.01-0.3 -> up to 1.0 (all features: best at
#     depth 4, learning rate 0.3); 1.0 is no shrinkage at all, the natural upper end; depth 1 is
#     the natural lower end;
#   - boosting min samples per leaf 1-20 -> 50 -> 100 (feature groups: best at 20, then at 50);
#   - naive Bayes alpha 0.01-10 -> up to 100 (feature groups: best at 10).
SOFTMAX_C = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
NB_ALPHA = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100]
GB_GRID = {"depth": [1, 2, 3, 4, 5, 6], "lr": [0.01, 0.03, 0.1, 0.3, 1.0], "leaf": [1, 5, 20, 50, 100]}


def make_folds(n_folds=5, repeats=3, seed=SEED):
    """(Repeated) K folds grouped by student id; identical to src/methodology/common.make_folds."""
    out = []
    for r in range(repeats):
        out += grouped_folds(ids, n_folds, seed + 1000 * r)
    return out


FOLDS = make_folds()                                # M3(a): 5 folds x 3 repeats = 15 folds


@contextlib.contextmanager
def vocab_threshold(min_df):
    """Temporarily set the vocabulary threshold m of features.py (words in at least m training answers)."""
    old = features.MIN_DOC_FREQ
    features.MIN_DOC_FREQ = min_df
    try:
        yield
    finally:
        features.MIN_DOC_FREQ = old


def build_fold(rows_tr, rows_va, min_df=features.MIN_DOC_FREQ):
    """Features of one split of the training data (row positions), fitted on rows_tr only.
    Rows with no answers are removed from rows_tr (NO_ANSWERS) but kept in rows_va."""
    rows_tr = np.asarray(rows_tr)[~NO_ANSWERS[rows_tr]]
    with vocab_threshold(min_df):
        Xtr, params = features.build_features(df.iloc[rows_tr])
        Xva = features.build_features(df.iloc[rows_va], params)
    return {"Xtr": Xtr, "Xva": Xva, "ytr": y[rows_tr], "yva": y[rows_va], "gtr": ids[rows_tr],
            "rows_tr": rows_tr, "rows_va": rows_va, "names": params["feature_names"]}


def fold_data(min_df=features.MIN_DOC_FREQ, folds=None):
    """Features of every fold in FOLDS (or `folds`)."""
    return [build_fold(tr, va, min_df) for tr, va in (FOLDS if folds is None else folds)]


# ---- Feature groups --------------------------------------------------------
GROUPS = ["text", "multi-select", "numeric"]


def column_groups(names):
    """Column indices of each feature group, read from the feature names of features.py.

    numeric = Q1, the Likert answers and the log price (standardised) plus every missing
    indicator (including those of Q8 and Q10), as in the proposal's ensemble.
    """
    names = np.asarray(names)
    starts = lambda *p: np.where([any(n.startswith(q) for q in p) for n in names])[0]
    return {"text": starts("text::"), "multi-select": starts("multi::"),
            "numeric": starts("num::", "missing::"), "all": np.arange(len(names))}


def nb_blocks(names):
    """Columns of each naive Bayes part: Gaussian (continuous), Bernoulli (0/1), multinomial (TF-IDF)."""
    names = np.asarray(names)
    starts = lambda *p: np.where([any(n.startswith(q) for q in p) for n in names])[0]
    return starts("num::"), starts("missing::", "multi::"), starts("text::")


# ---- Mixed naive Bayes -----------------------------------------------------
class MixedNB:
    """Naive Bayes with one likelihood per feature type, as in the proposal (Table 1):
    Gaussian for the standardised numeric columns, Bernoulli for the 0/1 columns (multi-hot and
    missing indicators), multinomial for the TF-IDF columns. The parts are conditionally
    independent given the class, so their log-likelihoods add up; the class prior is counted once.
    A part with no columns (when the model sees one feature group only) is skipped.
    """

    def __init__(self, alpha=1.0, gauss=(), bern=(), multi=(), var_smoothing=1e-9):
        self.alpha, self.var_smoothing = alpha, var_smoothing
        self.gauss, self.bern, self.multi = np.asarray(gauss, int), np.asarray(bern, int), np.asarray(multi, int)

    def _parts(self):
        return [(cols, make) for cols, make in [
            (self.gauss, lambda: GaussianNB(var_smoothing=self.var_smoothing)),
            (self.bern, lambda: BernoulliNB(alpha=self.alpha)),
            (self.multi, lambda: MultinomialNB(alpha=self.alpha))] if len(cols)]

    def fit(self, X, y_):
        self.classes_ = np.arange(N_CLASSES)
        self.models_ = [(cols, make().fit(X[:, cols], y_)) for cols, make in self._parts()]
        counts = np.bincount(y_, minlength=N_CLASSES)
        self.log_prior_ = np.log(counts / counts.sum())
        return self

    def joint_log_proba(self, X):
        # each part's predict_joint_log_proba = log P(c) + log P(x_part | c); remove the prior, add it once
        return sum(m.predict_joint_log_proba(X[:, cols]) - self.log_prior_ for cols, m in self.models_) \
            + self.log_prior_

    def predict_proba(self, X):
        J = self.joint_log_proba(X)
        J = J - J.max(axis=1, keepdims=True)
        P = np.exp(J)
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.joint_log_proba(X).argmax(axis=1)


# ---- Models ----------------------------------------------------------------
def make_model(family, params, names=None, cols=None):
    """A fresh model of one family. `cols` (indices into the feature columns) restricts naive
    Bayes to the parts present in those columns; the other families get X[:, cols] directly."""
    if family == "softmax":
        return LogisticRegression(C=params["C"], max_iter=5000, tol=1e-4)
    if family == "boosting":
        return GroupedEarlyStoppingGB(max_depth=params["depth"], learning_rate=params["lr"],
                                      min_samples_leaf=params["leaf"], max_stages=MAX_STAGES, patience=20,
                                      stop_fraction=0.1, random_state=SEED)
    if family == "naive_bayes":
        g, b, m = nb_blocks(names)
        if cols is not None:                                # positions of each part inside X[:, cols]
            pos = {c: i for i, c in enumerate(cols)}
            g, b, m = ([pos[c] for c in part if c in pos] for part in (g, b, m))
        return MixedNB(alpha=params["alpha"], gauss=g, bern=b, multi=m)
    raise ValueError(family)


def fit(model, X, y_, groups):
    """Fit, passing the student ids to models whose early stopping needs them."""
    if getattr(model, "needs_groups", False):
        return model.fit(X, y_, groups=groups)
    return model.fit(X, y_)


def _run_one(family, params, f, group):
    cols = column_groups(f["names"])[group]
    Xtr, Xva = f["Xtr"][:, cols], f["Xva"][:, cols]
    m = fit(make_model(family, params, f["names"], cols), Xtr, f["ytr"], f["gtr"])
    pred = m.predict(Xva)
    out = {"train acc": float((m.predict(Xtr) == f["ytr"]).mean()),
           "acc": float((pred == f["yva"]).mean()),
           "macro_f1": float(f1_score(f["yva"], pred, average="macro"))}
    if family == "boosting":
        out["stages"] = m.n_stages_
    return out


def grid(**values):
    """Every combination of the given hyperparameter values, as a list of dicts."""
    keys = list(values)
    return [dict(zip(keys, v)) for v in itertools.product(*values.values())]


def grid_search(family, settings, data, group="all", n_jobs=-1, extra=None):
    """Score every setting on every fold (in parallel). Returns one row per (setting, fold).

    `data` is a list of folds from fold_data(); `extra` adds constant columns (such as the
    vocabulary threshold m) to every row.
    """
    t0 = time.time()
    jobs = [(s, k) for s in settings for k in range(len(data))]
    res = Parallel(n_jobs=n_jobs)(delayed(_run_one)(family, s, data[k], group) for s, k in jobs)
    rows = [{**s, **(extra or {}), "fold": k, **r} for (s, k), r in zip(jobs, res)]
    print(f"{family} on {group}: {len(settings)} settings x {len(data)} folds in {time.time() - t0:.0f}s")
    return pd.DataFrame(rows)


def summarise(rows, keys):
    """Mean over the folds per setting, with the SD and the standard error (SD / sqrt(folds))."""
    agg = rows.groupby(keys).agg(cv=("acc", "mean"), sd=("acc", "std"), macro_f1=("macro_f1", "mean"),
                                 train=("train acc", "mean"), n=("acc", "size"))
    if "stages" in rows:
        agg["stages"] = rows.groupby(keys)["stages"].mean()
        agg["at stage cap"] = rows.groupby(keys)["stages"].apply(lambda s: int((s >= MAX_STAGES).sum()))
    agg["se"] = agg["sd"] / np.sqrt(agg["n"])
    return agg.reset_index().sort_values("cv", ascending=False).reset_index(drop=True)


def one_se_pick(summary, simplicity):
    """One-standard-error rule: among the settings whose CV accuracy is at least (best - 1 SE of
    the best), take the simplest. `simplicity` maps each setting (a row) to a sort key; the
    smallest key is the most regularised. Returns (best row, picked row)."""
    best = summary.iloc[0]
    ok = summary[summary["cv"] >= best["cv"] - best["se"]]
    picked = ok.loc[min(ok.index, key=lambda i: simplicity(ok.loc[i]))]
    return best, picked


def at_edge(summary, row, keys, grids):
    """For each hyperparameter, whether the value in `row` is the smallest or largest in the grid."""
    return {k: row[k] in (min(grids[k]), max(grids[k])) for k in keys if len(grids[k]) > 1}


def fold_scores(rows, setting):
    """Accuracy of one setting in each of the folds, in fold order."""
    sel = np.ones(len(rows), bool)
    for k, v in setting.items():
        sel &= np.isclose(rows[k], v) if isinstance(v, float) else (rows[k] == v)
    return rows[sel].sort_values("fold")["acc"].to_numpy()


def paired(a, b):
    """Paired comparison of two models over the same folds: mean gain of a over b, SE of the gain,
    and the number of folds where a is better / worse."""
    d = np.asarray(a) - np.asarray(b)
    return {"mean gain": d.mean(), "SE of gain": d.std(ddof=1) / np.sqrt(len(d)),
            "better / worse": f"{int((d > 0).sum())} / {int((d < 0).sum())}"}


# ---- Stacking --------------------------------------------------------------
def inner_oof_probs(rows_tr, bases, min_df=features.MIN_DOC_FREQ, n_inner=5, seed=7):
    """Out-of-fold probabilities of each base model on the rows of one training fold.

    Grouped `n_inner`-fold split by student inside rows_tr; features are rebuilt on each inner
    training part, so no inner validation student contributes to the vocabulary, scaling or
    the base model. `bases` maps each feature group to (family, params). Returns an
    (len(rows_tr), 3 * number of groups) matrix, groups in the order of `bases`.
    """
    out = np.zeros((len(rows_tr), N_CLASSES * len(bases)))
    for itr, iva in grouped_folds(ids[rows_tr], n_inner, seed):
        f = build_fold(rows_tr[itr], rows_tr[iva], min_df)
        groups = column_groups(f["names"])
        for j, (g, (family, params)) in enumerate(bases.items()):
            cols = groups[g]
            m = fit(make_model(family, params, f["names"], cols), f["Xtr"][:, cols], f["ytr"], f["gtr"])
            out[iva, N_CLASSES * j: N_CLASSES * (j + 1)] = m.predict_proba(f["Xva"][:, cols])
    return out


def base_probs(f, bases):
    """Each base model fitted on the fold's training part; its probabilities on the training and validation parts."""
    groups = column_groups(f["names"])
    P = []
    for g, (family, params) in bases.items():
        cols = groups[g]
        m = fit(make_model(family, params, f["names"], cols), f["Xtr"][:, cols], f["ytr"], f["gtr"])
        P.append(m.predict_proba(f["Xva"][:, cols]))
    return np.hstack(P)


STACK_C = [0.1, 1, 10, 100, 1000]  # stacking's C: the proposal's 0.1-10, extended while the best sat on the edge (M4(b))


def ensemble_fold(f, bases, min_df=features.MIN_DOC_FREQ, stack_C=STACK_C):
    """Accuracy and macro-F1 on one outer fold of soft voting and of stacking with each C.

    Soft voting averages the base models' probabilities. Stacking trains a softmax regression on
    the base models' out-of-fold probabilities inside the outer training fold (inner_oof_probs),
    then applies it to the base models refitted on the whole outer training fold.
    """
    k = len(bases)
    P_va = base_probs(f, bases)
    score = lambda pred: {"acc": float((pred == f["yva"]).mean()),
                          "macro_f1": float(f1_score(f["yva"], pred, average="macro"))}
    out = {"soft voting": score(sum(P_va[:, N_CLASSES * j: N_CLASSES * (j + 1)] for j in range(k)).argmax(1))}
    oof = inner_oof_probs(f["rows_tr"], bases, min_df)
    for C in stack_C:
        meta = LogisticRegression(C=C, max_iter=5000).fit(oof, f["ytr"])
        out[f"stacking C={C:g}"] = score(meta.predict(P_va))
    return out
