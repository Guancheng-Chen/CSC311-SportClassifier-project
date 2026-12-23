"""
Check src/early_stopping.py: the stopping set is drawn by student, never by row.

    python -m tests.test_early_stopping

Uses a small in-memory table only; reads and writes no files.
"""
import numpy as np

from src.early_stopping import GroupedEarlyStoppingGB, GroupedEarlyStoppingMLP, grouped_holdout


def toy(n_students=60, seed=0):
    """Three rows per student, one per class, with one informative feature."""
    rng = np.random.default_rng(seed)
    groups = np.repeat(np.arange(n_students), 3)
    y = np.tile(np.array(["Baseball", "Basketball", "Soccer"]), n_students)
    X = rng.normal(size=(len(y), 6))
    X[:, 0] += np.select([y == "Baseball", y == "Basketball"], [2.0, -2.0], 0.0)
    return X, y, groups


def main():
    X, y, groups = toy()

    # 1. The hold-out is a share of the students, and no student is on both sides
    for frac in (0.1, 0.15, 0.3):
        fit, stop = grouped_holdout(groups, frac, seed=311)
        assert not set(groups[fit]) & set(groups[stop]), "a student is in both the fitting and the stopping data"
        assert len(fit) + len(stop) == len(groups)
        assert len(set(groups[stop])) == round(frac * 60)
    print("  grouped hold-out ✅  no student is in both the fitting and the stopping data")

    # 2. Both models fit with groups, stop before the maximum, and predict every class name
    gb = GroupedEarlyStoppingGB(max_stages=500, patience=20).fit(X, y, groups=groups)
    assert 1 <= gb.n_stages_ < 500, gb.n_stages_
    # a larger learning rate so the toy problem is learned within a few epochs (one batch per epoch here)
    mlp = GroupedEarlyStoppingMLP(hidden_layer_sizes=(16,), alpha=1e-3, learning_rate_init=0.05,
                                  max_iter=1000, patience=20).fit(X, y, groups=groups)
    assert 1 <= mlp.n_epochs_ < 1000, mlp.n_epochs_
    for m in (gb, mlp):
        assert set(m.predict(X)) <= set(y) and (m.predict(X) == y).mean() > 0.5
    print(f"  early stopping ✅  boosting kept {gb.n_stages_} stages, MLP kept epoch {mlp.n_epochs_}")

    # 3. Same seed, same result
    gb2 = GroupedEarlyStoppingGB(max_stages=500, patience=20).fit(X, y, groups=groups)
    assert gb2.n_stages_ == gb.n_stages_ and (gb2.predict_proba(X) == gb.predict_proba(X)).all()
    print("  deterministic ✅")
    print("\nEarly-stopping tests passed ✅")


if __name__ == "__main__":
    main()
