"""
clean.py -- stateless data cleaning (the first layer of the feature pipeline)

What this file is for
    "Stateless" means that cleaning a row depends only on that row, never on
    statistics of the whole dataset. Training and prediction can therefore run
    exactly the same code without any information leaking between rows.

    Compare:
        clean.py     stateless ->  strip spaces, unify case, "I don't know" -> NaN, "3 to 5" -> 4
        features.py  stateful  ->  scaling and encoding with means / standard deviations /
                                   vocabularies learned on the training split

Rules
    - clean_raw() returns exactly as many rows as it receives; it never drops or
      adds a row. pred.py goes through it too, so one missing row would shift every
      later prediction onto the wrong respondent. Removing duplicates and unlabelled
      rows from the training data happens in load_split() in src/dataset.py.
    - build_features() calls clean_raw() itself; do not call it anywhere else.
    - Only the standard library, NumPy and pandas may be imported (pred.py uses
      this file).

Every rule below was decided on the training split during Data Exploration.
"""

import difflib
import re

import numpy as np
import pandas as pd

# Strings treated as missing in every column (case-insensitive, compared after stripping).
# Decided by looking at value_counts() in the notebooks.
NA_STRINGS = {
    "", "na", "n/a", "nan", "none", "null", "-", "--",
    "idk", "i don't know", "i dont know", "not sure", "no answer",
    "prefer not to say",
}

# Written non-answers that count as missing only in the free-text questions (features.TEXT_COLS), Q5(a).
# Not in NA_STRINGS, which applies to every column: "nothing" in Q12 must become $0.
TEXT_NA_STRINGS = {
    "unsure", "nothing", "no", "nil", "no idea", "no particular food", "no particular song",
    "i don't know any songs", "i don't no", "i dont know",
}

# The five Likert levels -> 1-5 (Q7(b)); text is lower case after norm_text
LIKERT_LEVELS = {"strongly disagree": 1, "disagree": 2, "neutral": 3, "agree": 4, "strongly agree": 5}

# Separator of the multi-select answers (a comma in the data)
MULTISELECT_SEP = ","


# ============================================================================
# Cell-level helpers
# ============================================================================

def _is_missing(x):
    """None or NaN."""
    return x is None or (isinstance(x, float) and np.isnan(x))


def norm_text(x):
    """Normalise any free-text or option text.

    Strips and collapses whitespace, lower-cases, and unifies quotes and dashes.
    Without this, 'Pizza ' and 'pizza' would become two different words.
    """
    if _is_missing(x):
        return np.nan
    s = str(x)
    s = s.replace("’", "'").replace("‘", "'")      # curly quotes -> straight quotes
    s = s.replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")      # en/em dash -> hyphen
    s = re.sub(r"\s+", " ", s).strip().lower()
    if s in NA_STRINGS:
        return np.nan
    return s


def to_number(x):
    """Turn a free-text answer that looks like a number into a number.

    Handles:
        "5"        -> 5.0
        "$12.50"   -> 12.5
        "3-5"      -> 4.0      (midpoint of a range)
        "about 20" -> 20.0
        "1,200"    -> 1200.0
        "ten"      -> NaN      (number words only occur in the price, which parse_price handles)
    """
    if _is_missing(x):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = norm_text(x)
    if _is_missing(s):
        return np.nan
    s = s.replace(",", "")
    nums = re.findall(r"-?\d+\.?\d*", s)
    if not nums:
        return np.nan
    if len(nums) >= 2 and re.search(r"\d\s*(-|to|~|–)\s*\d", s):
        return (float(nums[0]) + float(nums[1])) / 2.0      # midpoint of a range
    return float(nums[0])


# ---- Q12 ticket price: rules tried in order; the first that finds an amount wins ----
_PRICE_WORDS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50}


def _price_refusal(s):
    """"nothing" / "not willing" -> 0, but only when the answer has no number at all."""
    if not re.search(r"\d", s) and re.search(
            r"\b(nothing|not willing|no willing|not really willing|wouldn'?t pay|won'?t)\b", s):
        return 0.0
    return None


def _price_thousands(s):
    """"5k" -> 5000."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*k\b", s)
    return float(m.group(1)) * 1000 if m else None


def _price_range(s):
    """"$20-50" / "$2000 to $500" -> the midpoint, in either order."""
    m = re.search(r"(\d+(?:\.\d+)?)\s*\$?\s*(?:-|to|~)\s*\$?\s*(\d+(?:\.\d+)?)", s)
    return (float(m.group(1)) + float(m.group(2))) / 2 if m else None


def _price_number(s):
    """The first number: "$100", "80$", "50usd", "nothing more than 400"."""
    m = re.search(r"\d+(?:\.\d+)?", s)
    return float(m.group()) if m else None


def _price_words(s):
    """"thirty dollars" -> 30, "forty-five" -> 45."""
    m = re.search(r"\b(twenty|thirty|forty|fifty)(?:[\s-](five))?\b", s)
    return float(_PRICE_WORDS[m.group(1)] + (5 if m.group(2) else 0)) if m else None


def _price_couple_hundred(s):
    """"a couple hundred" -> 200."""
    return 200.0 if "couple hundred" in s else None


_PRICE_RULES = (_price_refusal, _price_thousands, _price_range, _price_number, _price_words,
                _price_couple_hundred)


def parse_price(x):
    """Q12 ticket price -> number (the rules of Q7(c)); NaN when the answer gives no amount
    ("very willing").

        "$100" / "80$" / "50USD"           -> 100 / 80 / 50
        "$20-50" / "$2000 to $500"         -> 35 / 1250   (midpoint of a range, in either order)
        "5k"                               -> 5000
        "thirty dollars" / "couple hundred"-> 30 / 200
        "nothing" / "not willing"          -> 0           (only when the answer has no number)
        "nothing more than 400"            -> 400
    """
    if _is_missing(x):
        return np.nan
    if isinstance(x, (int, float, np.number)):
        return float(x)
    s = norm_text(x)
    if not isinstance(s, str):
        return np.nan
    s = s.replace(",", "")
    for rule in _PRICE_RULES:
        value = rule(s)
        if value is not None:
            return value
    return np.nan


def split_multiselect(x, sep=None):
    """Multi-select answer -> sorted list of normalised options."""
    sep = sep or MULTISELECT_SEP
    s = norm_text(x)
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    parts = [norm_text(p) for p in s.split(sep)]
    return sorted({p for p in parts if isinstance(p, str) and p})


# ============================================================================
# Main entry point
# ============================================================================

def _schema():
    """The module that defines the column names (features.py). It is imported here, when first
    needed, because features.py imports this file."""
    try:
        from . import features
    except ImportError:     # a flat folder: clean.py and features.py side by side (tests)
        import features
    return features


def _header_key(name):
    """A header reduced to lower-case letters and digits, so that case, spaces and punctuation do not matter."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def _match_headers(headers, expected, min_similarity=0.6):
    """{header in the file: expected name} for the headers that differ from the expected names.

    A header equal to an expected name is kept. A header equal to one up to case, spaces and
    punctuation gets that name. The headers and names left over are then paired by similarity
    (difflib's ratio of their letters and digits), the most similar pair first and each used once,
    while the similarity is at least min_similarity. Pairing the best matches first keeps two
    similar questions (such as the colour and the song question) apart.
    """
    rename = {}
    names = [n for n in expected if n not in headers]
    free = [h for h in headers if h not in expected]
    by_key = {_header_key(n): n for n in names}
    for h in list(free):
        n = by_key.get(_header_key(h))
        if n in names:
            rename[h] = n
            names.remove(n)
            free.remove(h)
    pairs = sorted(((difflib.SequenceMatcher(None, _header_key(h), _header_key(n)).ratio(), i, j)
                    for i, h in enumerate(free) for j, n in enumerate(names)), reverse=True)
    used_h, used_n = set(), set()
    for score, i, j in pairs:
        if score < min_similarity:
            break
        if i not in used_h and j not in used_n:
            rename[free[i]] = names[j]
            used_h.add(i)
            used_n.add(j)
    return rename


def _normalise_column_names(df):
    """Find the training file's columns, whatever small changes another file's headers carry.

    Exported survey headers can carry line breaks and extra spaces, so whitespace is collapsed
    first. A file written by someone else may also change the case, the punctuation or some words
    of a question, so the headers are then matched to the training file's names (_match_headers).
    If no question is found by name and the file has exactly 12 other columns, they are taken in
    the training file's order. A file with the training file's headers is left unchanged.
    """
    df.columns = [re.sub(r"\s+", " ", str(c)).strip() for c in df.columns]
    schema = _schema()
    questions = list(schema.QUESTION_COLS)
    rename = _match_headers(list(df.columns), questions + [schema.ID_COL, schema.LABEL_COL])
    df.columns = [rename.get(c, c) for c in df.columns]
    if not any(q in df.columns for q in questions):
        others = [c for c in df.columns if c not in (schema.ID_COL, schema.LABEL_COL)]
        if len(others) == len(questions):
            by_order = dict(zip(others, questions))
            df.columns = [by_order.get(c, c) for c in df.columns]


def _normalise_strings(df):
    """norm_text on every string cell. Since pandas 3, text columns have dtype str rather than
    object; both are handled, or this step would be silently skipped under pandas 3."""
    for c in df.columns:
        if df[c].dtype == object or pd.api.types.is_string_dtype(df[c]):
            df[c] = df[c].map(norm_text)


def _likert_level(v):
    """A Likert answer -> 1-5 (Q7(b)); anything else -> missing."""
    return LIKERT_LEVELS.get(v, np.nan) if isinstance(v, str) else np.nan


def _text_or_missing(v):
    """A written non-answer in a free-text question ("unsure", "nothing", ...) -> missing (Q5(a))."""
    return np.nan if isinstance(v, str) and v.rstrip(".") in TEXT_NA_STRINGS else v


def _log_price(series):
    """Q12: parse the amount, then log10(x + 1) (Q7(c), Q3(a))."""
    return np.log10(series.map(parse_price).clip(lower=0) + 1)


def _convert_answers(df):
    """Turn each question type into usable values, column by column."""
    features = _schema()
    for c in features.NUMERIC_COLS:                       # Q1: the number itself
        if c in df.columns:
            df[c] = df[c].map(to_number)
    for c in features.LIKERT_COLS:                        # Q2-Q4: five levels -> 1-5
        if c in df.columns:
            df[c] = df[c].map(_likert_level)
    for c in features.PRICE_COLS:                         # Q12: log of the parsed amount
        if c in df.columns:
            df[c] = _log_price(df[c])
    for c in features.TEXT_COLS:                          # Q8-Q11: written non-answers -> missing
        if c in df.columns:
            df[c] = df[c].map(_text_or_missing)


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw CSV into a DataFrame that is tidy but not yet encoded.

    Training and prediction use this same function; there is no is_training branch.
    It never drops a row: the test CSV may have no label column, and a student who left all
    12 questions blank then has three identical rows, so dropping duplicates or unlabelled rows
    here would make pred.py return fewer predictions than input rows. Training rows are removed
    only in dataset.load_split.
    """
    df = df.copy()
    _normalise_column_names(df)
    _normalise_strings(df)
    _convert_answers(df)
    return df.reset_index(drop=True)
