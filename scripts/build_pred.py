"""
build_pred.py -- build the single-file pred.py for the Prediction Script submission.

    python scripts/build_pred.py [output path]     # default: dist/pred_submission/pred.py

The single file holds, in order:
    1. src/clean.py and 2. src/features.py, the cleaning and feature code used in training,
       with only their import lines removed;
    3. the prediction code of the repository's pred.py;
    4. params/final_model.npz (feature parameters and model weights), base64-encoded.
Each piece is cut at fixed markers, and every cut is checked, so a change in the source files
stops the build instead of producing a wrong file. tests/test_pred_single.py checks that the
built file predicts exactly like the repository's pred.py.
"""

import base64
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "dist" / "pred_submission" / "pred.py"

HEADER = '''"""
pred.py -- CSC311 project: prediction script (a single file).

    from pred import predict_all
    predict_all("test.csv")       # one of "Baseball", "Basketball", "Soccer" for every row

Imports only the standard library, NumPy and pandas, and needs no other file.

The model is a stacked ensemble: a softmax regression on the free-text answers, a softmax
regression on the multi-select answers, gradient-boosted regression trees on the numeric
answers, and a softmax regression that combines their class probabilities.

Contents
    1. Cleaning      the raw survey answers -> tidy values (the code used in training)
    2. Features      tidy values -> feature matrix, with the parameters learned in training
    3. Prediction    the ensemble's prediction in NumPy
    4. Parameters    the learned feature parameters and model weights (base64-encoded .npz)
"""

from __future__ import annotations

import base64
import difflib
import io
import json
import re
import sys

import numpy as np
import pandas as pd

class _ThisFile:
    """The cleaning code reads the column lists defined below as features.<NAME>; here they are
    names in this same file. Works however this file is loaded."""

    def __getattr__(self, name):
        return globals()[name]


features = _ThisFile()

'''


def cut(text, start, end=None, name=""):
    """The part of `text` from the line containing `start` up to (not including) the line containing `end`."""
    i = text.find(start)
    assert i >= 0, f"{name}: start marker not found: {start!r}"
    i = text.rfind("\n", 0, i) + 1
    if end is None:
        return text[i:]
    j = text.find(end, i)
    assert j >= 0, f"{name}: end marker not found: {end!r}"
    return text[i:text.rfind("\n", 0, j) + 1]


def replace_once(text, old, new, name=""):
    assert text.count(old) == 1, f"{name}: expected exactly one {old!r}, found {text.count(old)}"
    return text.replace(old, new)


def build(out=DEFAULT_OUT):
    clean = (ROOT / "src" / "clean.py").read_text(encoding="utf-8")
    feats = (ROOT / "src" / "features.py").read_text(encoding="utf-8")
    pred = (ROOT / "pred.py").read_text(encoding="utf-8")
    params = (ROOT / "params" / "final_model.npz").read_bytes()

    # 1. clean.py after its imports; the deferred `features` import is covered by the alias in HEADER
    clean_body = cut(clean, "import pandas as pd", name="clean.py").split("\n", 1)[1]
    clean_body = replace_once(clean_body, '''    try:
        from . import features
    except ImportError:     # a flat folder: clean.py and features.py side by side (tests)
        import features
''', "", name="clean.py")

    # 2. features.py after its imports (clean_raw, split_multiselect and norm_text are defined in section 1)
    feats_body = cut(feats, "except ImportError:          # a flat folder", name="features.py")
    feats_body = feats_body.split("\n", 2)[2]

    # 3. pred.py from _CACHE to the command-line block; the parameters come from section 4
    pred_body = cut(pred, "_CACHE = {}", 'if __name__ == "__main__":', name="pred.py")
    pred_body = replace_once(pred_body, "z = np.load(PARAMS_PATH, allow_pickle=False)",
                             "z = np.load(io.BytesIO(base64.b64decode(_PARAMS_B64)), allow_pickle=False)", name="pred.py")
    pred_body = replace_once(pred_body, 'raise ValueError(f"Unknown model kind in {PARAMS_PATH}: {kind}")',
                             'raise ValueError(f"Unknown model kind: {kind}")', name="pred.py")
    # the single-softmax "logreg" kind exists only for the repository's tests; the submission has one model
    pred_body = replace_once(pred_body, cut(pred_body, "def _proba_logreg(X, A):", "# ---- Interface", name="pred.py"),
                             "", name="pred.py")
    pred_body = replace_once(pred_body, """    elif kind == "logreg":
        P = _proba_logreg(X, A)
""", "", name="pred.py")

    blob = base64.encodebytes(params).decode("ascii")
    text = (HEADER
            + "# " + "=" * 76 + "\n# 1. Cleaning\n# " + "=" * 76 + "\n" + clean_body.rstrip() + "\n\n\n"
            + "# " + "=" * 76 + "\n# 2. Features\n# " + "=" * 76 + "\n" + feats_body.rstrip() + "\n\n\n"
            + "# " + "=" * 76 + "\n# 3. Prediction\n# " + "=" * 76 + "\n" + pred_body.rstrip() + "\n\n\n"
            + "# " + "=" * 76 + "\n# 4. Parameters: params/final_model.npz from training, base64-encoded\n# "
            + "=" * 76 + '\n_PARAMS_B64 = """\n' + blob + '"""\n\n\n'
            + 'if __name__ == "__main__":\n'
            + '    preds = predict_all(sys.argv[1])\n'
            + '    print(f"{len(preds)} predictions; the first 10: {preds[:10]}")\n')
    for leftover in (r"from \.", r"from src\b", r"import features\b", r"import clean\b", r"\bPARAMS_PATH\b", r"\bHERE\b"):
        assert not re.search(leftover, text), f"leftover {leftover!r} in the built file"
    compile(text, "pred.py", "exec")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out


if __name__ == "__main__":
    path = build(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT)
    print(f"built {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} ({path.stat().st_size / 1e6:.2f} MB)")
