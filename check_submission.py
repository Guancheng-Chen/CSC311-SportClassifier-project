"""
check_submission.py -- build the single-file pred.py and check it against the course rules.

    python check_submission.py [CSV to predict on, default data/valid.csv]

Builds dist/pred_submission/pred.py with scripts/build_pred.py (the feature code, the prediction
code and the model parameters in one file; this is the only file to upload to MarkUs) and checks:
    - Python 3.10 or later
    - it imports nothing but the standard library, NumPy and pandas
    - it contains no Chinese characters
    - it is at most 10 MB
    - predict_all runs in a fresh Python process started in that folder (no src/, no repository on
      the path, no other file), returns one prediction per input row, uses only the three exact
      class names, and makes 60 predictions in under a minute
    - the course's prediction-script contract: `from pred import predict_all`, one argument (the
      CSV file name), a Python list of str back, one per row in input order, a CSV without the label
      column, the official test format (the 12 questions only: no id and no label column, Piazza
      @254), any column order, repeated calls, `python pred.py <csv>`, any working directory
Exits with a non-zero code if any check fails.
"""

import ast
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, "dist", "pred_submission")
SUBMITTED = "pred.py"                              # the only file uploaded
ALLOWED_THIRD_PARTY = {"numpy", "pandas"}
MAX_TOTAL_MB = 10.0
MAX_SECONDS = 60.0
CLASSES = {"Baseball", "Basketball", "Soccer"}

ok = True


def check(label, passed, detail=""):
    global ok
    print(f"[{'PASS' if passed else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
    ok = ok and passed


def imported_modules(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            mods.add("." if node.level else node.module.split(".")[0])
    return mods


def build():
    sys.path.insert(0, os.path.join(ROOT, "scripts"))
    import build_pred
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    try:
        build_pred.build(os.path.join(OUT_DIR, SUBMITTED))
    except Exception as e:                         # a cut in the build script no longer matches
        check("single-file pred.py built", False, repr(e))
        return False
    check("single-file pred.py built", sorted(os.listdir(OUT_DIR)) == [SUBMITTED],
          f"{os.path.relpath(OUT_DIR, ROOT)}/{SUBMITTED}")
    return True


# The course's prediction-script contract, checked in a fresh Python
# process whose folder holds only the built pred.py. Prints one JSON line of results.
CONTRACT_CODE = r"""
import inspect, json, os, sys, tempfile, time
import numpy as np
import pandas as pd
sample = sys.argv[1]
sys.path.insert(0, os.getcwd())
t0 = time.time()
from pred import predict_all                       # how the course calls it
first = predict_all(sample)
r = {"seconds": time.time() - t0, "n": len(first)}
required = [q for q in inspect.signature(predict_all).parameters.values() if q.default is inspect.Parameter.empty]
r["one_param"] = len(required) == 1
r["is_list"] = type(first) is list
r["all_str"] = all(type(x) is str for x in first)
r["names"] = sorted(set(map(str, first)) - {"Baseball", "Basketball", "Soccer"})
df = pd.read_csv(sample)
tmp = tempfile.mkdtemp()
def write(frame, name):
    path = os.path.join(tmp, name)
    frame.to_csv(path, index=False)
    return path
no_label = df.drop(columns=[c for c in df.columns if str(c).strip().lower() == "label"])
r["no_label"] = list(predict_all(write(no_label, "no_label.csv"))) == list(first)
official = df.drop(columns=[c for c in df.columns if str(c).strip().lower() in ("id", "label")])
r["official_format"] = list(predict_all(write(official, "official_format.csv"))) == list(first)
perm = np.random.default_rng(0).permutation(len(df))
r["row_order"] = list(predict_all(write(df.iloc[perm], "rows.csv"))) == [first[i] for i in perm]
r["column_order"] = list(predict_all(write(df[list(df.columns[::-1])], "columns.csv"))) == list(first)
r["repeat"] = list(predict_all(sample)) == list(first)
print(json.dumps(r))
"""


def run_child(args, cwd, extra_env=None):
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env.update(extra_env or {})
    return subprocess.run([sys.executable, *args], cwd=cwd, env=env, capture_output=True, text=True)


def contract_checks(sample):
    """Run the built pred.py exactly as the course does and check every rule of its contract."""
    import pandas as pd
    n_rows = len(pd.read_csv(sample))
    out = run_child(["-c", CONTRACT_CODE, sample], cwd=OUT_DIR)
    check("`from pred import predict_all` works in a fresh process with only pred.py in the folder",
          out.returncode == 0, out.stderr.strip().splitlines()[-1] if out.returncode else "")
    if out.returncode != 0:
        return
    r = json.loads(out.stdout.strip().splitlines()[-1])
    check("predict_all takes exactly one argument, the CSV file name", r["one_param"])
    check("returns a Python list", r["is_list"])
    check("one prediction per input row, in the same order", r["n"] == n_rows and r["row_order"],
          f"{r['n']} predictions for {n_rows} rows; shuffled rows give shuffled predictions: {r['row_order']}")
    check("every prediction is a str: Baseball / Basketball / Soccer, exact spelling",
          r["all_str"] and not r["names"], f"other values: {r['names']}" if r["names"] else "")
    check("works when the CSV has no label column (same predictions)", r["no_label"])
    check("works on the official test format: the 12 questions, no id and no label (same predictions)",
          r["official_format"])
    check("does not depend on the column order", r["column_order"])
    check("a second call gives the same predictions", r["repeat"])
    per60 = r["seconds"] / max(n_rows, 1) * 60
    check(f"60 predictions in under {MAX_SECONDS:.0f} s (including loading)", per60 < MAX_SECONDS,
          f"{r['seconds']:.2f} s for {n_rows} rows, about {per60:.2f} s per 60")
    cli = run_child([SUBMITTED, sample], cwd=OUT_DIR)
    check("runs from the command line: python pred.py <csv>", cli.returncode == 0 and "predictions" in cli.stdout,
          cli.stderr.strip().splitlines()[-1] if cli.returncode else cli.stdout.strip())
    elsewhere = run_child(["-c", "import sys, pred; print(len(pred.predict_all(sys.argv[1])))", sample],
                          cwd=os.path.dirname(sample), extra_env={"PYTHONPATH": OUT_DIR})
    check("works when called from another working directory", elsewhere.returncode == 0
          and elsewhere.stdout.strip() == str(n_rows), elsewhere.stderr.strip()[-200:])


def main():
    sample = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "valid.csv"))
    check("Python 3.10 or later", sys.version_info >= (3, 10), f"running {sys.version_info.major}.{sys.version_info.minor}")
    if not build():
        sys.exit(1)
    path = os.path.join(OUT_DIR, SUBMITTED)
    text = open(path, encoding="utf-8").read()

    bad = sorted(m for m in imported_modules(path)
                 if m not in sys.stdlib_module_names and m not in ALLOWED_THIRD_PARTY)
    check("imports only the standard library, NumPy and pandas", not bad, f"also imports {bad}" if bad else "")
    cjk = re.findall(r"[\u3400-\u9fff\uf900-\ufaff]+", text)
    check("no Chinese characters", not cjk, f"found {cjk[:5]}" if cjk else "")
    mb = os.path.getsize(path) / 1e6
    check(f"at most {MAX_TOTAL_MB} MB", mb <= MAX_TOTAL_MB, f"{mb:.2f} MB")

    if not os.path.exists(sample):
        print(f"[SKIP] {sample} not found; prediction checks skipped")
    else:
        contract_checks(sample)

    print("\n" + (f"All checks passed. Upload {os.path.relpath(path, ROOT)}." if ok else "Some checks failed."))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
