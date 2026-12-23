"""
features.py -- the feature pipeline of the final model, shared by training and pred.py

Three rules
    1. Import only the standard library, NumPy and pandas. pred.py imports this
       file, and a single sklearn import here would break the submission.
    2. The tuning (src/methodology/tuning.py, notebooks m5a and m5b), the final model
       (src/final_model.py) and pred.py all build their features here. Some exploration
       notebooks and the early methodology notebooks (m1b-m4a, m7) use a separate encoder,
       src/data_exploration/common.encode. Change the logic here, and increase FEATURE_VERSION
       by one.
    3. pred.py never recomputes a mean or rebuilds a vocabulary; everything is
       read from params.

Interface
    X, params = build_features(df)              # training: learn the parameters from df
    X         = build_features(df, params)      # prediction: apply learned parameters

    params is a plain JSON-serialisable dict (no NumPy objects). After training
    it is saved together with the model weights in params/final_model.npz.

Column order
    params["feature_names"] is the single source of truth: the i-th model weight
    always belongs to feature_names[i]. build_features checks this at the end.
"""

from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

try:
    from .clean import clean_raw, split_multiselect, norm_text
except ImportError:          # a flat folder: features.py and clean.py side by side (tests)
    from clean import clean_raw, split_multiselect, norm_text

# Increase by one whenever the feature logic in this file changes.
# pred.py checks it and stops with an error on a mismatch, rather than
# silently returning wrong predictions.
FEATURE_VERSION = 4

# ============================================================================
# Data schema
# ============================================================================

# The original column names of the 12 questions (the survey wording)
Q1_EASE = 'How easy do you think it would be for someone with no prior experience to start playing this sport recreationally? Rate it on a scale from 0 to 10, where 0 means extremely difficult and 10 means extremely easy.'
Q2_STRATEGY = 'Success in this sport depends heavily on strategy and planning.'
Q3_INJURY = 'Players must be comfortable with a high risk of injury.'
Q4_BRILLIANCE = 'Individual brilliance can outweigh teamwork in this sport.'
Q5_WHERE = 'Where might you play this sport?'
Q6_SEASON = 'During which seasons would you be most likely to play this sport recreationally in Toronto?'
Q7_MUSIC = 'What types of music do you most associate with this sport?'
Q8_FOOD = 'What foods and drinks do you associate with watching this sport in the place or culture you know best?'
Q9_COLOUR = 'What colour do you associate with this sport?'
Q10_SONG = 'Which song do you associate with this sport?'
Q11_FEELING = 'How do you feel when you watch this sport?'
Q12_PRICE = 'How much would you be willing to pay for a decent seat at a professional competition of this sport?'

# The 12 questions in the order of the training file; clean.py matches other files' headers to these names
QUESTION_COLS: list[str] = [Q1_EASE, Q2_STRATEGY, Q3_INJURY, Q4_BRILLIANCE, Q5_WHERE, Q6_SEASON, Q7_MUSIC,
                            Q8_FOOD, Q9_COLOUR, Q10_SONG, Q11_FEELING, Q12_PRICE]

# How each type is handled (decided in Data Exploration, Q1(a) and Q7)
# Numeric question: the number itself (Q1, 0-10)
NUMERIC_COLS: list[str] = [Q1_EASE]

# Likert questions: clean_raw maps the five levels to 1-5; afterwards treated as numeric (Q7(b))
LIKERT_COLS: list[str] = [Q2_STRATEGY, Q3_INJURY, Q4_BRILLIANCE]

# Ticket price: clean_raw parses the amount with parse_price and takes log10(x+1);
# afterwards treated as numeric (Q7(c), Q3(a))
PRICE_COLS: list[str] = [Q12_PRICE]

# Single-choice questions: none (the colour question is treated as text, Q7(d))
CATEGORICAL_COLS: list[str] = []

# Multi-select questions: multi-hot (Q7(a))
MULTISELECT_COLS: list[str] = [Q5_WHERE, Q6_SEASON, Q7_MUSIC]

# Free-text questions: TF-IDF (Q7(d)(e))
TEXT_COLS: list[str] = [Q8_FOOD, Q9_COLOUR, Q10_SONG, Q11_FEELING]

# The two text questions whose missingness depends on the class get an extra "was missing" column (Q5(c))
TEXT_MISSING_INDICATOR_COLS: list[str] = [Q8_FOOD, Q10_SONG]

# Name of the label column
LABEL_COL = "label"

# Student id: used only to split the data by respondent, never as a feature
ID_COL = "id"

# The three class names; their order must not change (column k of the model output = CLASSES[k]).
# They must match the required spelling and capitalisation exactly: pred.py returns these strings
# (the course requires this exact spelling and capitalisation)
CLASSES: list[str] = ["Baseball", "Basketball", "Soccer"]

# ---- Feature-engineering hyperparameters (chosen in Data Exploration, Q6-Q7) ----
MAX_VOCAB_PER_TEXT_COL = 200   # maximum number of words kept per text question
MIN_DOC_FREQ = 3               # a word must appear in at least this many training answers
CLIP_QUANTILES = (0.01, 0.99)  # clipping quantiles for the price (PRICE_COLS); Q1 and Likert are not clipped (Q6)
TEXT_WEIGHTING = "tfidf"       # "binary" | "count" | "log1p" | "tfidf" (Q7(d): TF-IDF, stop words kept)


# ============================================================================
# Helpers
# ============================================================================

def _tokenize(s):
    """Training and prediction use the same tokenizer. Changing it means changing FEATURE_VERSION."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    return re.findall(r"[a-z0-9']+", str(s).lower())


def _fit_vocab(texts, max_size, min_df):
    """Choose the vocabulary from training texts, sorted by (document frequency desc, word) for reproducibility."""
    df_count = {}
    for t in texts:
        for w in set(_tokenize(t)):
            df_count[w] = df_count.get(w, 0) + 1
    items = [(w, c) for w, c in df_count.items() if c >= min_df]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    return [w for w, _ in items[:max_size]]


# ---- Reading and checking ----------------------------------------------------

def _clean_same_rows(df):
    """clean_raw(df), checking that no row was dropped or added: pred.py must return one
    prediction per input row, in order."""
    n_in = len(df)
    df = clean_raw(df)
    if len(df) != n_in:
        raise RuntimeError(f"clean_raw turned {n_in} rows into {len(df)} rows. "
                           f"It must not drop rows, or pred.py's predictions would be misaligned.")
    return df


def _column(df, c, n):
    """Column c of the cleaned table, or an all-missing column if the CSV does not have it."""
    return df[c] if c in df.columns else pd.Series([np.nan] * n)


def _new_params():
    """Empty parameters, filled while fitting on the training data."""
    return {"feature_version": FEATURE_VERSION, "numeric": {}, "categorical": {},
            "multiselect": {}, "text": {}, "feature_names": []}


def _check_version(params):
    """Stop if the parameters were fitted by a different version of this file."""
    if params.get("feature_version") != FEATURE_VERSION:
        raise RuntimeError(
            f"Feature version mismatch: params are v{params.get('feature_version')}, "
            f"features.py is v{FEATURE_VERSION}. "
            f"The model parameters do not match the preprocessing code; retrain and export again."
        )


def _check_columns(X, names, params):
    """Last safeguard: the number and names of the columns must match training exactly."""
    if X.shape[1] != params["n_features"] or names != params["feature_names"]:
        raise RuntimeError(
            "The feature matrix does not match the one seen in training!\n"
            f"  training had {params['n_features']} columns, now there are {X.shape[1]}.\n"
            "  The schema or the cleaning logic has changed; retrain and export the parameters again."
        )


# ---- Numeric columns: Q1, Likert 1-5, log price --------------------------------

def _fit_numeric(col, clip):
    """Parameters of one numeric column, from the training data.

    Only the price is clipped, at the training 1%/99% quantiles (Q6(c)). Q1 and the Likert answers
    are bounded already; clipping them would merge rare extreme levels (such as "strongly disagree"
    in Q2) into their neighbours.
    """
    if clip and col.notna().any():
        lo = float(np.nanquantile(col, CLIP_QUANTILES[0]))
        hi = float(np.nanquantile(col, CLIP_QUANTILES[1]))
    else:
        lo = hi = None                                     # clip(None, None) does nothing
    med = float(np.nanmedian(col)) if col.notna().any() else 0.0
    clipped = col.clip(lo, hi).fillna(med)
    mu = float(clipped.mean())
    sd = float(clipped.std(ddof=0)) or 1.0
    return {"lo": lo, "hi": hi, "median": med, "mean": mu, "std": sd}


def _numeric_block(col, p):
    """Two columns: the value clipped, filled with the training median and standardised; and a 0/1
    indicator of whether it was missing."""
    clipped = col.clip(p["lo"], p["hi"]).fillna(p["median"])
    z = ((clipped - p["mean"]) / p["std"]).to_numpy(dtype=float).reshape(-1, 1)
    miss = col.isna().to_numpy(dtype=float).reshape(-1, 1)
    return np.hstack([z, miss])


# ---- Single-choice and multi-select questions ------------------------------------

def _one_hot(values, categories):
    """One 0/1 column per training category; a value never seen in training gives all zeros."""
    M = np.zeros((len(values), len(categories)), dtype=float)
    index = {v: j for j, v in enumerate(categories)}
    for i, v in enumerate(values):
        j = index.get(v)
        if j is not None:
            M[i, j] = 1.0
    return M


def _multi_hot(parsed_rows, options):
    """One 0/1 column per training option; options never seen in training are ignored."""
    M = np.zeros((len(parsed_rows), len(options)), dtype=float)
    index = {v: j for j, v in enumerate(options)}
    for i, row in enumerate(parsed_rows):
        for o in row:
            j = index.get(o)
            if j is not None:
                M[i, j] = 1.0
    return M


# ---- Free-text questions: bag of words -------------------------------------------

def _word_counts(texts, vocab):
    """How often each vocabulary word occurs in each answer; words outside the vocabulary are ignored."""
    index = {w: j for j, w in enumerate(vocab)}
    M = np.zeros((len(texts), len(vocab)), dtype=float)
    for i, t in enumerate(texts):
        for w in _tokenize(t):
            j = index.get(w)
            if j is not None:
                M[i, j] += 1.0
    return M


def _fit_idf(counts):
    """Smoothed inverse document frequency from the training answers: ln((1 + n) / (1 + df)) + 1."""
    n = counts.shape[0]
    dfreq = (counts > 0).sum(axis=0)
    return (np.log((1 + n) / (1 + dfreq)) + 1).tolist()


def _tfidf(counts, idf):
    """TF-IDF (Q7(e)): term frequency 1 + ln(count), times the training idf, then every answer is
    scaled to unit length."""
    M = np.where(counts > 0, 1 + np.log(np.where(counts > 0, counts, 1)), 0.0) * np.asarray(idf, dtype=float)
    norms = np.sqrt((M ** 2).sum(axis=1, keepdims=True))
    return M / np.where(norms > 0, norms, 1.0)


def _weight_counts(counts, text_params):
    """Turn word counts into the chosen text representation (TEXT_WEIGHTING)."""
    if TEXT_WEIGHTING == "binary":
        return (counts > 0).astype(float)
    if TEXT_WEIGHTING == "log1p":
        return np.log1p(counts)
    if TEXT_WEIGHTING == "tfidf":
        return _tfidf(counts, text_params["idf"])
    return counts


# ---- One function per feature type ------------------------------------------------
# Each returns (list of feature matrices, list of column names). While fitting (fitting=True)
# it also stores the parameters it learns in `params`; otherwise it only reads them.

def _numeric_features(df, n, params, fitting):
    """Q1, the Likert answers (1-5) and the log price: standardised value + missing indicator."""
    blocks, names = [], []
    for c in NUMERIC_COLS + LIKERT_COLS + PRICE_COLS:
        col = pd.to_numeric(_column(df, c, n), errors="coerce")
        if fitting:
            params["numeric"][c] = _fit_numeric(col, clip=c in PRICE_COLS)
        blocks.append(_numeric_block(col, params["numeric"][c]))
        names += [f"num::{c}", f"missing::{c}"]
    return blocks, names


def _categorical_features(df, n, params, fitting):
    """Single-choice questions: one-hot over the training categories."""
    blocks, names = [], []
    for c in CATEGORICAL_COLS:
        col = _column(df, c, n)
        if fitting:
            params["categorical"][c] = sorted({v for v in col.dropna().unique()})
        cats = params["categorical"][c]
        blocks.append(_one_hot(col.to_numpy(), cats))
        names += [f"cat::{c}={v}" for v in cats]
    return blocks, names


def _multiselect_features(df, n, params, fitting):
    """Multi-select questions: one 0/1 column per training option."""
    blocks, names = [], []
    for c in MULTISELECT_COLS:
        parsed = [split_multiselect(v) for v in _column(df, c, n).to_numpy()]
        if fitting:
            params["multiselect"][c] = sorted({o for row in parsed for o in row})
        opts = params["multiselect"][c]
        blocks.append(_multi_hot(parsed, opts))
        names += [f"multi::{c}={o}" for o in opts]
    return blocks, names


def _text_features(df, n, params, fitting):
    """Free-text questions: TF-IDF over each question's training vocabulary, plus a missing
    indicator for the questions whose missingness depends on the class (Q5(c))."""
    blocks, names = [], []
    for c in TEXT_COLS:
        col = _column(df, c, n)
        texts = col.to_numpy()
        if fitting:
            params["text"][c] = {"vocab": _fit_vocab(texts, MAX_VOCAB_PER_TEXT_COL, MIN_DOC_FREQ),
                                 "weighting": TEXT_WEIGHTING}
        vocab = params["text"][c]["vocab"]
        counts = _word_counts(texts, vocab)
        if fitting and TEXT_WEIGHTING == "tfidf":
            params["text"][c]["idf"] = _fit_idf(counts)
        blocks.append(_weight_counts(counts, params["text"][c]))
        names += [f"text::{c}::{w}" for w in vocab]
        if c in TEXT_MISSING_INDICATOR_COLS:
            blocks.append(col.isna().to_numpy(dtype=float).reshape(-1, 1))
            names.append(f"missing::{c}")
    return blocks, names


# ============================================================================
# Main entry point
# ============================================================================

def build_features(df: pd.DataFrame, params: dict | None = None):
    """Raw DataFrame -> numeric feature matrix X.

    Parameters
    ----------
    df : DataFrame read from the raw CSV (not yet cleaned; this function calls clean_raw)
    params : None for training; otherwise the learned parameters to apply

    Returns
    -------
    training:   (X, params)
    prediction: X
    """
    fitting = params is None
    if fitting:
        params = _new_params()
    else:
        _check_version(params)
    df = _clean_same_rows(df)
    n = len(df)
    blocks, names = [], []
    for part in (_numeric_features, _categorical_features, _multiselect_features, _text_features):
        part_blocks, part_names = part(df, n, params, fitting)
        blocks += part_blocks
        names += part_names
    X = np.hstack(blocks) if blocks else np.zeros((n, 0))
    if fitting:
        params["feature_names"] = names
        params["n_features"] = X.shape[1]
    else:
        _check_columns(X, names, params)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    return (X, params) if fitting else X


def build_labels(df: pd.DataFrame) -> np.ndarray:
    """Label column -> array of class indices 0/1/2, in the order of CLASSES.

    clean_raw lower-cases the label, so the comparison here ignores case;
    CLASSES keeps the required spelling, and pred.py outputs exactly that.
    """
    df = clean_raw(df)
    index = {norm_text(c): i for i, c in enumerate(CLASSES)}
    y = df[LABEL_COL].map(lambda v: index.get(norm_text(v)))
    if y.isna().any():
        bad = df.loc[y.isna(), LABEL_COL].unique()[:5]
        raise ValueError(f"The label column has values outside CLASSES: {bad}. "
                         f"Unify the aliases in clean.py first.")
    return y.to_numpy(dtype=int)


def params_to_json(params: dict) -> str:
    return json.dumps(params, ensure_ascii=False, sort_keys=True)
