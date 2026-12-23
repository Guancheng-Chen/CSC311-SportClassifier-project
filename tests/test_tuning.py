"""
Check src/methodology/tuning.py, the code behind the final grid search and the tuned ensemble.

    python -m tests.test_tuning

Reads data/train.csv only (through tuning.py); writes no files except the experiments/ folder
that tuning.py creates if it is missing.
"""
import numpy as np
from sklearn.naive_bayes import MultinomialNB

from src.methodology import common
from src.methodology import tuning as t


def test_same_folds_as_proposal():
    """The 15 folds are the ones every proposal notebook uses (common.make_folds(5, 3)); tuning removes
    the no-answer rows from the training parts in build_fold, make_folds removes them up front."""
    for (a_tr, a_va), (b_tr, b_va) in zip(t.FOLDS, common.make_folds(5, 3)):
        assert np.array_equal(a_tr[~t.NO_ANSWERS[a_tr]], b_tr) and np.array_equal(a_va, b_va)


def test_folds_grouped_by_student():
    """No student has rows on both sides of any fold, and the inner stacking split is grouped too."""
    for tr, va in t.FOLDS:
        assert not set(t.ids[tr]) & set(t.ids[va])
    tr, _ = t.FOLDS[0]
    for itr, iva in t.grouped_folds(t.ids[tr], 5, 7):
        assert not set(t.ids[tr][itr]) & set(t.ids[tr][iva])


def test_rows_without_answers_only_left_out_of_training():
    """The 7 rows with all 12 answers missing never train a model, but are still scored."""
    assert t.NO_ANSWERS.sum() == 7
    for f in t.fold_data(folds=t.FOLDS[:5]):
        assert not t.NO_ANSWERS[f["rows_tr"]].any()
    scored = np.concatenate([va for _, va in t.FOLDS[:5]])
    assert t.NO_ANSWERS[scored].sum() == 7


def test_every_fold_helper_uses_the_same_rule():
    """Data Exploration and proposal notebooks (training_folds, make_folds) follow the same rules as
    the tuning: students never split, rows with no answers only left out of training."""
    from src.data_exploration import common as de
    assert np.array_equal(de.NO_ANSWERS, t.NO_ANSWERS)
    for tr, va in de.training_folds(5, 311) + common.make_folds(5, 3):
        assert not set(t.ids[tr]) & set(t.ids[va])
        assert not de.NO_ANSWERS[tr].any()
    scored = np.concatenate([va for _, va in common.make_folds(5, 1)])
    assert sorted(scored) == list(range(len(t.df)))          # every row, no-answer rows included, is scored once


def test_vocab_threshold_restored():
    """vocab_threshold changes m only inside the with block."""
    before = t.features.MIN_DOC_FREQ
    with t.vocab_threshold(7):
        assert t.features.MIN_DOC_FREQ == 7
    assert t.features.MIN_DOC_FREQ == before


def test_mixed_nb_counts_prior_once():
    """With the multinomial part only, MixedNB gives the same probabilities as MultinomialNB."""
    f = t.fold_data(folds=t.FOLDS[:1])[0]
    cols = t.column_groups(f["names"])["text"]
    m = t.make_model("naive_bayes", {"alpha": 0.3}, f["names"], cols).fit(f["Xtr"][:, cols], f["ytr"])
    ref = MultinomialNB(alpha=0.3).fit(f["Xtr"][:, cols], f["ytr"])
    assert np.allclose(m.predict_proba(f["Xva"][:, cols]), ref.predict_proba(f["Xva"][:, cols]))


def test_groups_cover_all_columns():
    """The three feature groups split the columns with no overlap and nothing left out."""
    names = t.fold_data(folds=t.FOLDS[:1])[0]["names"]
    g = t.column_groups(names)
    parts = np.concatenate([g[k] for k in t.GROUPS])
    assert sorted(parts.tolist()) == list(range(len(names)))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
