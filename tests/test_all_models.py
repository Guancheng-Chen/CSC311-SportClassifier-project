"""
Check that pred.py's NumPy prediction for a single softmax regression ('logreg') matches scikit-learn exactly
(the final ensemble is checked by tests/test_pred_ensemble.py).

    python -m tests.test_all_models

Rerun it after any change to the prediction code in pred.py or to the parameter format.

Runs in a temporary folder (tests/sandbox.py) and never touches the real data/ and params/.
"""
import os

import numpy as np

import pred
from src import dataset, features
from src.bundle import save_bundle
from tests.sandbox import sandbox


def check(box, params, Xva, kind, sk_model, arrays, extra=None):
    save_bundle(box.params_path, kind, params, arrays, extra)
    pred._CACHE.clear()
    got = pred.predict_all(box.valid_csv)
    want = [features.CLASSES[k] for k in sk_model.predict(Xva)]
    assert len(got) == len(want), f"{kind}: pred.py returned {len(got)} predictions, expected {len(want)}"
    diff = sum(a != b for a, b in zip(got, want))
    mb = os.path.getsize(box.params_path) / 1e6
    print(f"  {kind:8s} {diff}/{len(want)} predictions differ, parameter file {mb:.2f} MB "
          f"{'✅' if diff == 0 else '❌'}")
    assert diff == 0, f"{kind}: the NumPy prediction does not match scikit-learn"


def main():
    with sandbox() as box:
        Xtr, ytr, params = dataset.load_xy("train")
        Xva, _ = dataset.load_xy("valid", params)
        print(f"train {Xtr.shape}  valid {Xva.shape}\n")

        # ---- logreg ----
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
        check(box, params, Xva, "logreg", m,
              {"W": m.coef_.astype(np.float32), "b": m.intercept_.astype(np.float32)})

    print("\nlogreg: the NumPy prediction matches scikit-learn; the real data/ and params/ are unchanged.")


if __name__ == "__main__":
    main()
