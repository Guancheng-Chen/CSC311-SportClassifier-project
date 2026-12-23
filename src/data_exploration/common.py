"""
common.py -- the setup shared by every Data Exploration notebook

The first cell of each notebook runs

    from src.data_exploration.common import *

which
    - loads data/train.csv (the training split only)
    - gives the 12 questions short names, so plot axes stay readable
    - defines the column groups used during exploration (decided in q1a_column_types,
      q7b_likert_encoding and q7d_text_features)

These column groups serve the exploration only; the final schema is at the top of src/features.py.
"""

import json  # noqa: F401  (used by the notebooks)
from pathlib import Path

import matplotlib.pyplot as plt  # noqa: F401  (used by the notebooks)
import numpy as np
import pandas as pd

from src import clean, features
from src.experiment_log import save_result  # noqa: F401  (used by the notebooks)

pd.set_option("display.max_columns", 100)
pd.set_option("display.width", 200)

ROOT = Path(__file__).resolve().parents[2]      # repository root
FIGS = ROOT / "docs" / "figs"                   # figures used in the proposal are saved here
FIGS.mkdir(parents=True, exist_ok=True)         # the submitted code has no docs/, so create it

df = pd.read_csv(ROOT / "data" / "train.csv")   # training split only

# ---- Short names of the questions -------------------------------------------
SHORT = dict(zip(df.columns[1:13], [
    "Q1 ease", "Q2 strategy", "Q3 injury", "Q4 brilliance", "Q5 where", "Q6 season",
    "Q7 music", "Q8 food", "Q9 colour", "Q10 song", "Q11 feeling", "Q12 price"]))
Q = {name: col for col, name in SHORT.items()}   # short name -> original column name


def short(col):
    return SHORT.get(col, col)


CLASS_COLORS = {"Baseball": "#4C72B0", "Basketball": "#DD8452", "Soccer": "#55A868"}

# ---- Column groups for exploration (decided in Q1(a), Q7(b), Q7(d)) -----------
# The Likert answers are finally encoded as ordinal 1-5; they sit in CATEGORICAL_COLS
# here only so that their frequencies can be shown per level
NUMERIC_COLS = [Q["Q1 ease"], Q["Q12 price"]]
CATEGORICAL_COLS = [Q["Q2 strategy"], Q["Q3 injury"], Q["Q4 brilliance"]]
MULTISELECT_COLS = [Q["Q5 where"], Q["Q6 season"], Q["Q7 music"]]
TEXT_COLS = [Q["Q8 food"], Q["Q9 colour"], Q["Q10 song"], Q["Q11 feeling"]]
LABEL_COL = features.LABEL_COL      # "label"
ID_COL = features.ID_COL            # "id", used only to split the data, never as a feature

# Rows whose 12 answers are all missing carry no information: they are left out of every training
# part (Q5(c)), as in src/dataset.load_split and the final model, and kept in validation parts.
NO_ANSWERS = df[[c for c in df.columns if c not in (LABEL_COL, ID_COL)]].isna().all(axis=1).to_numpy()


def training_folds(n_folds=5, seed=311):
    """K folds grouped by student id (src/cv.grouped_folds), with the rows that have no answers
    removed from each training part."""
    from src.cv import grouped_folds
    return [(tr[~NO_ANSWERS[tr]], va) for tr, va in grouped_folds(df[ID_COL].values, n_folds, seed)]


LIKERT_ORDER = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]
LIKERT_MAP = {level: i + 1 for i, level in enumerate(LIKERT_ORDER)}


# ---- Price parsing (rules decided in Q7(c); also in clean.py) ----------------
import re as _re

_PRICE_WORDS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}


def parse_price(x):
    """Q12 ticket price -> number. Rules and evidence in q7c_price_parsing.ipynb.

    The production version is parse_price in src/clean.py (same logic); this copy keeps
    the exploration notebooks reproducible.
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = clean.norm_text(x)
    if not isinstance(s, str):
        return np.nan
    s = s.replace(",", "")
    # "not willing to pay" means $0, but only when the answer has no number ("nothing more than 400" is 400)
    if not _re.search(r"\d", s) and _re.search(
            r"\b(nothing|not willing|no willing|not really willing|wouldn'?t pay|won'?t)\b", s):
        return 0.0
    m = _re.search(r"(\d+(?:\.\d+)?)\s*k\b", s)
    if m:                                   # 5k -> 5000
        return float(m.group(1)) * 1000
    m = _re.search(r"(\d+(?:\.\d+)?)\s*\$?\s*(?:-|to|~)\s*\$?\s*(\d+(?:\.\d+)?)", s)
    if m:                                   # midpoint of a range (in either order)
        return (float(m.group(1)) + float(m.group(2))) / 2
    m = _re.search(r"\d+(?:\.\d+)?", s)
    if m:                                   # a number, a number with a unit, an upper bound, a number in a sentence
        return float(m.group())
    m = _re.search(r"\b(twenty|thirty|forty|fifty)(?:[\s-](five))?\b", s)
    if m:                                   # thirty dollars -> 30
        return _PRICE_WORDS[m.group(1)] + (5 if m.group(2) else 0)
    if "couple hundred" in s:
        return 200.0
    return np.nan                           # answers such as "very willing" have no amount


# ---- Missing values (rules decided in Q5; also in clean.TEXT_NA_STRINGS) -------
# Applies only to the free-text questions Q8-Q11; "no particular type" in Q7 is a survey
# option, and "nothing" in Q12 means $0
EXTRA_MISSING = {"unsure", "nothing", "no", "nil", "no idea", "no particular food",
                 "no particular song", "i don't know any songs", "i don't no", "i dont know"}


def is_missing(col):
    """Whether each row of a column counts as missing: empty cells, clean.NA_STRINGS and, for text questions, EXTRA_MISSING."""
    norm = df[col].map(clean.norm_text)
    if col in TEXT_COLS:
        return norm.isna() | norm.str.rstrip(".").isin(EXTRA_MISSING)
    return norm.isna()


def ordinal_frame():
    """Numeric and ordinal columns: Q1, the Likert answers as 1-5, the parsed price and its log10(x+1)."""
    price = df[Q["Q12 price"]].map(parse_price)
    return pd.DataFrame({
        "Q1 ease": df[Q["Q1 ease"]],
        **{short(c): df[c].map(LIKERT_MAP) for c in CATEGORICAL_COLS},
        "Q12 price": price,
        "Q12 log10(price+1)": np.log10(price + 1),
    })


# ---- Features built with the chosen encodings (rules of Q5-Q8; also in features.py) ----
def numeric_raw(rows, lengths=False):
    """Numeric block (not imputed, not scaled): Q1, the Likert answers as 1-5, log10(price+1).

    With lengths=True it also returns the word count of each text answer, used only as
    evidence in Q9(a): answer length separates the classes only weakly and is not a feature.
    """
    out = pd.DataFrame(index=rows)
    out["Q1 ease"] = df.loc[rows, Q["Q1 ease"]]
    for c in CATEGORICAL_COLS:
        out[short(c)] = df.loc[rows, c].map(LIKERT_MAP)                        # Q7(b)
    out["Q12 log price"] = np.log10(df.loc[rows, Q["Q12 price"]].map(parse_price) + 1)   # Q7(c), Q3(a)
    if lengths:
        for c in TEXT_COLS:
            out[f"{short(c)} length"] = df.loc[rows, c].map(lambda s: len(features._tokenize(s)))
    return out


def text_values(col, rows=None):
    """Free-text column -> array of normalised strings. Empty cells and written non-answers
    (is_missing, Q5(a)) become "", as in features.py, so they are all zeros in the bag of words."""
    rows = df.index if rows is None else rows
    norm = df.loc[rows, col].map(clean.norm_text)
    return norm.where(~is_missing(col).loc[rows], "").fillna("").astype(str).values


def _text(rows, col):
    return text_values(col, rows)


def encode(fit_rows, rows):
    """Encode rows into three feature blocks with the chosen encodings; every parameter is fitted on fit_rows only.

    Returns (num, num_names, mh, mh_names, tf, tf_names):
        num  price clipped at the 1%/99% quantiles of fit_rows, imputed with the fit_rows median, not scaled (see Q8)
        mh   multi-hot 0/1 (Q7(a))
        tf   TF-IDF with log term frequency, unit-length rows and stop words kept (Q7(d)(e));
             written non-answers are all zeros (Q5(a))
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    num_fit, num = numeric_raw(fit_rows), numeric_raw(rows)
    # Only the price is clipped at the 1%/99% quantiles of fit_rows (Q6(c), as in features.py); Q1 and Likert are not
    lo, hi = num_fit["Q12 log price"].quantile([0.01, 0.99])
    num_fit["Q12 log price"] = num_fit["Q12 log price"].clip(lo, hi)
    num["Q12 log price"] = num["Q12 log price"].clip(lo, hi)
    num = num.fillna(num_fit.median())
    mh, mh_names = [], []
    for c in MULTISELECT_COLS:
        opts = sorted({o for v in df.loc[fit_rows, c].dropna() for o in clean.split_multiselect(v)})
        mh.append(np.array([[o in clean.split_multiselect(v) for o in opts] for v in df.loc[rows, c]], dtype=float))
        mh_names += [f"{short(c).split()[0]} {o}" for o in opts]
    tf, tf_names = [], []
    for c in TEXT_COLS:
        vec = TfidfVectorizer(token_pattern=r"[a-z0-9']+", min_df=3, max_features=200, sublinear_tf=True)
        vec.fit(_text(fit_rows, c))
        tf.append(vec.transform(_text(rows, c)).toarray())
        tf_names += [f"{short(c).split()[0]} '{w}'" for w in vec.get_feature_names_out()]
    return (num.to_numpy(float), list(num.columns), np.hstack(mh), mh_names, np.hstack(tf), tf_names)
