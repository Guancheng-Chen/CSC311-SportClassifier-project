"""
Check that pred.py reproduces the final model (the stacked ensemble) exactly.

    python -m tests.test_pred_ensemble

1. The ensemble trained by src/final_model.py on the training split scores exactly the validation
   accuracy reported in src/results/r1_validation_comparison (experiments/r1_validation.json).
2. pred.py's NumPy prediction gives the same class for every validation row as scikit-learn, and
   the same probabilities up to rounding.
3. A flat folder (pred.py, features.py, clean.py, final_model.npz side by side, no src/)
   gives the same predictions in a fresh Python process.

Reads data/train.csv and data/valid.csv; writes only to a temporary folder (params/ is untouched).
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)                                  # src/dataset.py reads data/ relative to the repository root

import pred                                      # noqa: E402
from src import dataset, features, final_model  # noqa: E402

VALID_CSV = str(ROOT / "data" / "valid.csv")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="csc311_pred_"))
    saved = pred.PARAMS_PATH
    try:
        train = final_model.training_rows(train_only=True)
        valid = dataset.load_split("valid")
        y_va = features.build_labels(valid)
        ens = final_model.train(train)
        P_sk = final_model.predict_proba(ens, valid)

        # 1. the same model as the validation comparison
        r1 = json.loads((ROOT / "experiments" / "r1_validation.json").read_text())
        acc = float((P_sk.argmax(1) == y_va).mean())
        assert r1["final"] == "ensemble", r1["final"]
        assert acc == r1["valid"]["ensemble"]["accuracy"], (acc, r1["valid"]["ensemble"]["accuracy"])
        print(f"ok  trained ensemble reproduces the validation accuracy of r1: {acc:.4f}")

        # 2. NumPy prediction == scikit-learn prediction
        params = tmp / "final_model.npz"
        final_model.export(ens, params)
        pred.PARAMS_PATH = str(params)
        pred._CACHE.clear()
        got = pred.predict_all(VALID_CSV)
        want = [features.CLASSES[k] for k in P_sk.argmax(1)]
        assert got == want, f"{sum(a != b for a, b in zip(got, want))} of {len(want)} predictions differ"
        b = pred._load()
        P_np = pred._proba_stacked_ensemble(features.build_features(valid, b["feature_params"]), b["arrays"], b["extra"])
        gap = float(np.abs(P_np - P_sk).max())
        assert gap < 1e-9, gap
        print(f"ok  pred.py matches scikit-learn on all {len(want)} validation rows (largest probability gap {gap:.1e})")

        # 3. the flat folder, in a fresh process
        sub = tmp / "submission"
        sub.mkdir()
        for src, dst in [(ROOT / "pred.py", "pred.py"), (ROOT / "src" / "features.py", "features.py"),
                         (ROOT / "src" / "clean.py", "clean.py"), (params, "final_model.npz")]:
            shutil.copy(src, sub / dst)
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        code = f"import json, pred; print(json.dumps(pred.predict_all({VALID_CSV!r})))"
        out = subprocess.run([sys.executable, "-c", code], cwd=sub, env=env, capture_output=True, text=True)
        assert out.returncode == 0, out.stderr
        flat = json.loads(out.stdout.strip().splitlines()[-1])
        assert flat == want, "the flat folder predicts differently"
        assert "src" not in os.listdir(sub)
        print(f"ok  the flat folder ({', '.join(sorted(os.listdir(sub)))}) predicts the same in a fresh process")
    finally:
        pred.PARAMS_PATH = saved
        pred._CACHE.clear()
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
