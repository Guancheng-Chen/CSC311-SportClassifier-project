"""
Check the single-file pred.py built by scripts/build_pred.py.

    python -m tests.test_pred_single

It must predict exactly like the repository's pred.py (which tests/test_pred_ensemble.py checks
against scikit-learn), with the same class probabilities, when it is the only file in a fresh
folder and runs in a fresh Python process. Checked on the validation split, the training split
(including the rows with no answers) and a label-free CSV with duplicate and empty rows, as the
hidden test set may have. Reads data/train.csv and data/valid.csv; writes only to a temporary
folder.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_pred  # noqa: E402
import pred        # noqa: E402  (the repository's pred.py, reading params/final_model.npz)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="csc311_single_"))
    try:
        folder = tmp / "submission"
        built = build_pred.build(folder / "pred.py")
        assert sorted(os.listdir(folder)) == ["pred.py"]

        valid = pd.read_csv(ROOT / "data" / "valid.csv")
        hidden = valid.drop(columns=["label"])
        hidden = pd.concat([hidden, hidden.iloc[:5]], ignore_index=True)       # duplicate rows
        empty = hidden.iloc[[0]].copy()
        empty.iloc[0, 1:] = None                                               # a row with no answers
        hidden = pd.concat([hidden, empty, empty], ignore_index=True)
        hidden_csv = tmp / "hidden.csv"
        hidden.to_csv(hidden_csv, index=False)
        csvs = [ROOT / "data" / "valid.csv", ROOT / "data" / "train.csv", hidden_csv]

        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        code = "import json, sys, pred; print(json.dumps([pred.predict_all(p) for p in sys.argv[1:]]))"
        out = subprocess.run([sys.executable, "-c", code, *map(str, csvs)], cwd=folder, env=env,
                             capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        single = json.loads(out.stdout.strip().splitlines()[-1])
        pred._CACHE.clear()
        for path, got in zip(csvs, single):
            want = pred.predict_all(str(path))
            assert got == want, f"{path.name}: {sum(a != b for a, b in zip(got, want))} predictions differ"
            print(f"ok  {path.name}: all {len(want)} predictions identical")

        spec = importlib.util.spec_from_file_location("pred_single", built)
        single_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(single_mod)
        X = pred.features.build_features(pd.read_csv(csvs[1]), pred._load()["feature_params"])
        b, s = pred._load(), single_mod._load()
        P_repo = pred._proba_stacked_ensemble(X, b["arrays"], b["extra"])
        P_single = single_mod._proba_stacked_ensemble(X, s["arrays"], s["extra"])
        assert np.array_equal(P_repo, P_single), float(np.abs(P_repo - P_single).max())
        print(f"ok  identical class probabilities on {len(X)} training rows; file size {built.stat().st_size / 1e6:.2f} MB")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
