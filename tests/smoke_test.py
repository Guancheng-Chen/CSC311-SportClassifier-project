"""
End-to-end smoke test on fake data: split -> features -> train -> export -> pred.py.

    python -m tests.smoke_test

Runs in a temporary folder (tests/sandbox.py) and never touches the real data/ and params/.
The fake data has the real column names and format (tests/make_fake_data.py).
"""
import os

import numpy as np
import pandas as pd

import pred
from src import dataset, features, metrics
from src.bundle import save_bundle
from tests.sandbox import sandbox


def main():
    with sandbox() as box:
        # 1. split: done by id inside the sandbox; check that no id is in two splits
        ids = {name: set(dataset.load_split(name)[features.ID_COL])
               for name in ("train", "valid")}
        assert not ids["train"] & ids["valid"], "train and valid share an id"

        # 2. features: fitting mode and prediction mode must agree
        Xtr, ytr, params = dataset.load_xy("train")
        Xva, yva = dataset.load_xy("valid", params)
        print(f"\ntrain {Xtr.shape}, valid {Xva.shape}, {params['n_features']} features")
        assert Xtr.shape[1] == Xva.shape[1]
        # feature names look like "num::column", "multi::column=option", "text::column::word"
        source_cols = {n.split("::")[1].split("=")[0] for n in params["feature_names"]}
        assert features.ID_COL not in source_cols, "the id became a feature"

        # 3. train a softmax regression and export it
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(max_iter=2000).fit(Xtr, ytr)
        s = metrics.summary(yva, m.predict(Xva), 3, features.CLASSES)
        print("\nscikit-learn on the validation split:")
        print(metrics.pretty(s, features.CLASSES))
        save_bundle(box.params_path, "logreg", params,
                    arrays={"W": m.coef_.astype(np.float32),
                            "b": m.intercept_.astype(np.float32)})

        # 4. pred.py (NumPy only) must give exactly the same predictions
        got = pred.predict_all(box.valid_csv)
        want = [features.CLASSES[k] for k in m.predict(Xva)]
        diff = sum(a != b for a, b in zip(got, want))
        print(f"\npredictions that differ between pred.py and scikit-learn: {diff} / {len(want)}")
        assert diff == 0, "the NumPy prediction does not match scikit-learn: a bug in the export or the prediction"

        # 4b. a test CSV like the course's: an id, no label, and exact duplicate rows
        #     (a student who left all 12 questions blank has three identical rows without the label).
        #     pred.py must return one prediction per row, spelled exactly as required.
        hidden = pd.read_csv(box.valid_csv).drop(columns=[features.LABEL_COL])
        blank = hidden.iloc[[0, 0, 0]].copy()
        blank.loc[:, [c for c in hidden.columns if c != features.ID_COL]] = np.nan
        hidden = pd.concat([hidden.iloc[:5], blank, hidden.iloc[[0]], hidden.iloc[5:]],
                           ignore_index=True)
        assert hidden.duplicated().sum() >= 3, "the constructed test CSV should contain duplicate rows"
        hidden_csv = os.path.join(box.data_dir, "hidden_like.csv")
        hidden.to_csv(hidden_csv, index=False)

        got = pred.predict_all(hidden_csv)
        assert len(got) == len(hidden), \
            f"pred.py returned {len(got)} predictions for {len(hidden)} rows: predictions would be misaligned"
        want = [features.CLASSES[k]
                for k in m.predict(features.build_features(hidden, params))]
        assert got == want, "with duplicate rows, pred.py does not match scikit-learn"
        official = {"Baseball", "Basketball", "Soccer"}
        assert set(got) <= official, f"wrong spelling in the output: {set(got) - official}"
        print(f"\nsimulated test CSV (no label, {hidden.duplicated().sum()} duplicate rows): "
              f"{len(hidden)} rows -> {len(got)} predictions, spelled {sorted(set(got))}")

        # 5. the feature-version guard must raise an error
        bumped = dict(params, feature_version=999)
        try:
            features.build_features(dataset.load_split("valid"), bumped)
            raise AssertionError("a version mismatch raised no error: the guard does not work")
        except RuntimeError as e:
            print(f"\nversion guard works: {str(e)[:60]}...")

    print("\n" + "=" * 60)
    print("Smoke test passed; the real data/ and params/ are unchanged.")
    print("=" * 60)


if __name__ == "__main__":
    main()
