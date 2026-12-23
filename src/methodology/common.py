"""
common.py -- the setup shared by every Methodology notebook

The first cell of each notebook runs

    from src.methodology.common import *

On top of the Data Exploration setup (src/data_exploration/common.py: the training split,
short names, column groups, price parsing, missing-value rules, encode()) it provides
    - fold_features(tr, va): the four feature groups of one fold (text / multi-select /
      numeric / all), with every parameter fitted on the training fold only
    - make_folds(n_folds, repeats, seed): (repeated) K folds grouped by student id, without the
      rows that have no answers in the training parts

Reads data/train.csv only. The validation split is used only at the end, to compare the
tuned models, and the test split is held out.
"""

from sklearn.preprocessing import StandardScaler

from src.cv import grouped_folds  # noqa: F401  (used by m7_stacking_pilot)
from src.data_exploration.common import *  # noqa: F401,F403

y = df[LABEL_COL].values


def missing_indicators(rows):
    """Missing indicators of the numeric columns plus those of Q8 and Q10 (decided in Q5(c))."""
    ind = numeric_raw(rows).isna().astype(float).add_prefix("missing ")
    for c in [Q["Q8 food"], Q["Q10 song"]]:
        ind[f"missing {short(c)}"] = is_missing(c).loc[rows].astype(float).values
    return ind.to_numpy(float)


def fold_features(tr, va):
    """The four feature groups of one fold (tr, va are row positions in df); encoding and scaling are fitted on the training fold only (Q8(c), M3(b))."""
    rtr, rva = df.index[tr], df.index[va]
    ntr, _, mtr, _, ttr, _ = encode(rtr, rtr)
    nva, _, mva, _, tva, _ = encode(rtr, rva)
    sc = StandardScaler().fit(ntr)                               # Q8: standardise the numeric columns only
    ntr = np.hstack([sc.transform(ntr), missing_indicators(rtr)])
    nva = np.hstack([sc.transform(nva), missing_indicators(rva)])
    return {"text": (ttr, tva), "multi-select": (mtr, mva), "numeric": (ntr, nva),
            "all": (np.hstack([ntr, mtr, ttr]), np.hstack([nva, mva, tva]))}


def make_folds(n_folds=5, repeats=1, seed=311):
    """K folds grouped by id; with repeats > 1, redraws with a new seed each time and returns every (tr, va).
    Rows with no answers are left out of each training part (training_folds)."""
    out = []
    for r in range(repeats):
        out += training_folds(n_folds, seed + 1000 * r)
    return out
