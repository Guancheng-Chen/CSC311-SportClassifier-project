"""
make_code_zip.py -- build code.zip for the final submission (MarkUs, project_report).

    python scripts/make_code_zip.py                   # runs the notebooks with the csc311-project kernel
    python scripts/make_code_zip.py --kernel python3

The handout (section 3.5) asks for "all the .py and/or .ipynb files used to develop your final model",
without the data folder. The package is not graded; it is the evidence behind the report. This script:

  1. extracts the files listed in INCLUDE from the last commit (git HEAD), so nothing uncommitted or
     untracked gets in, and adds data/split_manifest.json from disk (the split record; no data rows);
  2. runs every notebook that is stored without outputs from top to bottom, so the reader sees every
     output. The notebooks stored with outputs (m5a, m5b, r1, r3) are kept exactly as committed: r1
     and r3 each use their split once only, and m5a and m5b take long;
  3. checks that the rerun notebooks rewrote their experiments/*.csv files with the same results (byte
     for byte, apart from wall-clock timing columns), and that
     src.final_model run from the package reproduces params/final_model.npz;
  4. writes dist/code.zip and checks it: no data files, no absolute paths, and no Chinese characters
     except in the one notebook output that shows a respondent's own answers (see CJK_ALLOWED).

The repository itself is not changed.
"""

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dist" / "code.zip"
TOP = "code"                      # folder name inside the zip
TMP_PREFIX = "code_zip_"
JUPYTER = shutil.which("jupyter", path=str(Path(sys.executable).parent)) or "jupyter"   # same environment

# Committed files to package (paths relative to the repository root).
INCLUDE = [
    "src",                          # cleaning, features, splits, CV, tuning, final model; all notebooks
    "pred.py", "params/final_model.npz", "scripts/build_pred.py",       # the prediction script
    "check_submission.py", "scripts/check_clean_env.sh", "tests",       # the checks behind it
    "experiments",                  # saved raw results (scores per setting, fold and partition)
    "requirements.txt",
]
DROP = ["src/data_exploration/README.md", "src/methodology/README.md"]  # internal team notes, not English
EXTRA_FROM_DISK = ["data/split_manifest.json"]                       # untracked: data/ is ignored by git

# Chinese characters may appear only here: one validation respondent answered in Chinese, the error
# table prints that row, and the report's error analysis cites it.
CJK_ALLOWED = {"src/results/r1_validation_comparison.ipynb": "outputs"}
CJK = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uf900-\ufaff\uff00-\uffef]")
TEXT_SUFFIXES = {".py", ".ipynb", ".md", ".json", ".csv", ".sh", ".txt"}

README = """# CSC311 Final Project: code

This archive holds the code behind every number, table and figure in our final report, and the code
that produces the submitted `pred.py`. Every notebook is saved with its outputs, so nothing needs to be
run to check a number. The data files are not included.

## Where each part of the report comes from

| Report | Code |
|---|---|
| Data Exploration (Section 2) | `src/data_exploration/q*.ipynb`. The tag in each notebook's title (e.g. `[Q4(b)]`) is the template's guiding question it answers. |
| Train/validation/test split | `src/split_data.py` (grouped by student `id`, 70/15/15, seed 311); `data/split_manifest.json` records the row counts and SHA-256 digests. |
| Cleaning and features | `src/clean.py`, `src/features.py`; the same code is used for training and inside `pred.py`. |
| Cross-validation and early stopping | `src/cv.py` (5 folds x 3 repeats, grouped by student), `src/early_stopping.py` (holds out whole students). |
| Model families, training setup, hyperparameter search (Section 3) | `src/methodology/tuning.py`; `m5a_full_grid_search.ipynb` (Figure 1) and `m5b_tuned_ensemble.ipynb`. The other `m*.ipynb` notebooks are the earlier screening, validation curves and pilots. |
| Results (Section 4): Table 3, Figure 2, the final choice | `src/results/r1_validation_comparison.ipynb` |
| Final model | `src/final_model.py` retrains the chosen ensemble on train + validation and writes `params/final_model.npz`. |
| Test estimate | `src/results/r3_test_estimate.ipynb` |
| Prediction script | `pred.py` (NumPy and pandas only) predicts from `params/final_model.npz`; `scripts/build_pred.py` joins it with `src/clean.py`, `src/features.py` and the parameters into the single submitted file. |
| Checks | `check_submission.py`, `scripts/check_clean_env.sh` and `tests/` (`python -m tests.<name>`). |
| Saved results | `experiments/*.csv` and `experiments/*.json`, written by the notebooks. |

The exploration and methodology notebooks were first written for the proposal, so their headers also
say where the proposal used them.

## How to rerun

1. Use Python 3.11 and install the packages in `requirements.txt`.
2. Put the course file `csc311_project_training_202609.csv` in `data/` and run
   `python -m src.split_data data/csc311_project_training_202609.csv`. The split is deterministic, so it
   recreates our `train.csv`, `valid.csv` and `test.csv`, and the `data/split_manifest.json` it writes is
   byte-identical to the one included here (keep a copy to compare).
3. The exploration notebooks and the methodology notebooks `m1b` to `m4a` and `m7` each run on their own
   and load only `data/train.csv` (`q2_split` also hashes the other two files, to check that they are
   unchanged, without loading them).
4. Then, in this order:
   - `src/methodology/m5a_full_grid_search.ipynb`: tunes the three families (writes `experiments/m5a_tuned.json`);
   - `src/methodology/m5b_tuned_ensemble.ipynb`: tunes the ensemble (writes `experiments/m5b_ensemble.json`);
   - `src/results/r1_validation_comparison.ipynb`: the one use of the validation split;
   - `python -m src.final_model`: retrains the chosen model on train + validation;
   - `src/results/r3_test_estimate.ipynb`: the one use of the test split. It only runs with the
     environment variable `CSC311_UNSEAL_TEST=yes`.
5. `python scripts/build_pred.py` writes the submitted single-file `dist/pred_submission/pred.py`.
"""


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def extract(build):
    """The committed versions of INCLUDE, plus the split record from disk."""
    r = subprocess.run(["git", "archive", "--format=tar", "HEAD", "--", *INCLUDE], cwd=ROOT, capture_output=True)
    if r.returncode != 0:
        sys.exit(r.stderr.decode())
    with tarfile.open(fileobj=io.BytesIO(r.stdout)) as t:
        t.extractall(build, filter="data")
    for rel in DROP:
        (build / rel).unlink()
    for rel in EXTRA_FROM_DISK:
        (build / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, build / rel)
    (build / "README.md").write_text(README, encoding="utf-8")


def has_outputs(nb):
    cells = json.loads(nb.read_text(encoding="utf-8"))["cells"]
    return any(c["cell_type"] == "code" and c.get("outputs") for c in cells)


def link_data(build):
    """The notebooks need the split files while they run; they are links, and never packaged."""
    for f in (ROOT / "data").glob("*.csv"):
        (build / "data" / f.name).symlink_to(f)
    (build / "docs" / "figs").mkdir(parents=True, exist_ok=True)      # some notebooks save figures here


def run_notebooks(build, kernel):
    notebooks = sorted(build.glob("src/*/*.ipynb"))
    to_run = [nb for nb in notebooks if not has_outputs(nb)]
    kept = [nb.relative_to(build).as_posix() for nb in notebooks if has_outputs(nb)]
    print(f"Kept with their committed outputs: {', '.join(kept)}")
    failed = []
    for nb in to_run:
        t0 = time.time()
        r = run([JUPYTER, "execute", "--inplace", f"--kernel_name={kernel}", "--timeout=3000", nb.name],
                cwd=nb.parent)
        ok = r.returncode == 0
        print(f"  {'ok' if ok else 'FAILED':6s} {nb.relative_to(build)}  ({time.time() - t0:.0f}s)")
        if not ok:
            failed.append((nb.name, r.stderr[-1500:]))
    return to_run, failed


TIMING_COLUMNS = ["seconds"]       # wall-clock fit times (m1b_screening.csv) cannot repeat exactly


def snapshot(folder):
    return {p.name: p.read_bytes() for p in sorted(folder.glob("*.csv"))}


def same_results(old, new):
    """Byte-identical, or identical once the wall-clock timing columns are left out."""
    if old == new:
        return True
    a, b = (pd.read_csv(io.BytesIO(x)) for x in (old, new))
    timing = [c for c in TIMING_COLUMNS if c in a.columns]
    return bool(timing) and a.drop(columns=timing).equals(b.drop(columns=timing))


def check_model(build):
    """src.final_model, run from the package, must reproduce the shipped parameter file."""
    out = build / "final_model_check.npz"
    r = run([sys.executable, "-m", "src.final_model", "--out", str(out)], cwd=build)
    if r.returncode != 0:
        return [f"src.final_model failed: {r.stderr[-800:]}"]
    a, b = np.load(build / "params" / "final_model.npz"), np.load(out)
    out.unlink()
    problems = ["params/final_model.npz: key sets differ"] if set(a.files) != set(b.files) else []
    problems += [f"params/final_model.npz: {k} differs" for k in a.files
                 if k in b.files and not np.array_equal(a[k], b[k])]
    return problems


def write_zip(build):
    OUT.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(build.rglob("*")):
            rel = p.relative_to(build)
            if p.is_dir() or p.is_symlink() or rel.parts[0] == "docs" or "__pycache__" in rel.parts:
                continue
            z.write(p, Path(TOP) / rel)


def cjk_hits(rel, text):
    """Chinese characters in a packaged file, except where CJK_ALLOWED permits them."""
    if not rel.endswith(".ipynb"):
        return bool(CJK.search(text))
    for cell in json.loads(text)["cells"]:
        if CJK.search("".join(cell["source"])):
            return True
        if CJK.search(json.dumps(cell.get("outputs", []), ensure_ascii=False)) and CJK_ALLOWED.get(rel) != "outputs":
            return True
    return False


def check_zip():
    problems = []
    home = str(Path.home())
    with zipfile.ZipFile(OUT) as z:
        for name in z.namelist():
            rel = name[len(TOP) + 1:]
            if rel.startswith("data/") and rel != "data/split_manifest.json":
                problems.append(f"data file: {rel}")
            if rel.endswith(".csv") and not rel.startswith("experiments/"):
                problems.append(f"CSV outside experiments/: {rel}")
            if rel.endswith("_predictions.csv"):
                problems.append(f"per-row predictions: {rel}")
            if Path(rel).suffix in TEXT_SUFFIXES:
                text = z.read(name).decode("utf-8")
                if home in text or str(ROOT) in text or TMP_PREFIX in text:
                    problems.append(f"absolute path: {rel}")
                if cjk_hits(rel, text):
                    problems.append(f"Chinese characters: {rel}")
        n = len(z.namelist())
    return problems, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="csc311-project")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix=TMP_PREFIX) as tmp:
        build = Path(tmp)
        extract(build)
        link_data(build)
        before = snapshot(build / "experiments")
        print("Running the notebooks stored without outputs:")
        ran, failed = run_notebooks(build, args.kernel)
        for name, err in failed:
            print(f"\n=== {name} failed ===\n{err}")
        after = snapshot(build / "experiments")
        problems = [f"{name} failed" for name, _ in failed]
        problems += [f"experiments/{f} changed when its notebook was rerun"
                     for f in before if f in after and not same_results(before[f], after[f])]
        problems += [f"experiments/{f} is written by a notebook but not committed" for f in after if f not in before]
        print("Checking that src.final_model reproduces params/final_model.npz ...")
        problems += check_model(build)
        if problems:
            sys.exit("Not packaged:\n  " + "\n  ".join(problems))
        write_zip(build)
    problems, n = check_zip()
    if problems:
        OUT.unlink()
        sys.exit("The zip failed its checks and was deleted:\n  " + "\n  ".join(problems))
    print(f"\nWrote {OUT.relative_to(ROOT)}: {n} files, {len(ran)} notebooks rerun, "
          f"{OUT.stat().st_size / 1e6:.1f} MB. No data files, no absolute paths, English only "
          f"(apart from the respondent answers in {', '.join(CJK_ALLOWED)}).")


if __name__ == "__main__":
    main()
