# CSC311 Sport Classifier

Course project for CSC311 (Introduction to Machine Learning), University of Toronto, Fall 2026.
Team: Guancheng Chen, Zuhao Yang, Peter Luo.

The task is a three-class classification problem: given one survey response (numeric, Likert,
multi-select and free-text answers), predict which sport it describes — Baseball, Basketball or
Soccer. The final prediction script runs on NumPy and pandas only.

This repository holds the code, experiment scores and final report that we wrote ourselves. The
course handout, starter code, report template and the survey data set are not included, at the
instructors' request, so the training scripts cannot be rerun from this repository alone.

## Approach

- **One feature pipeline** (`src/features.py`, `src/clean.py`) shared by training and prediction:
  standardised numeric and Likert answers, a parsed and log-scaled price, multi-hot encodings of
  the multi-select answers, and TF-IDF for the free-text answers, with missing-value indicators.
- **Splits grouped by respondent.** Each respondent answered once per sport, so the
  train/validation/test split and every cross-validation fold keep a respondent's rows together
  (`src/split_data.py`, `src/cv.py`). The test split was set aside once and read once.
- **Three model families** tuned on the same grouped folds: softmax regression, gradient-boosted
  trees and a mixed naive Bayes (`models/`, `src/methodology/`).
- **Final model: a stacked ensemble** that gives each feature group the family that suits it —
  softmax regression for the text and multi-select features, boosted trees for the numeric ones —
  combined by a softmax meta-model trained on out-of-fold probabilities (`src/final_model.py`).
- **Pure-NumPy inference.** `scripts/build_pred.py` builds the single-file `pred.py`, and the tests
  check that its output matches scikit-learn exactly.

## Results

| Model | CV accuracy (15 grouped folds) | Validation accuracy |
|---|---|---|
| Softmax regression | 0.909 | 0.902 |
| Naive Bayes | 0.905 | 0.902 |
| Gradient boosting | 0.904 | 0.932 |
| Stacked ensemble (final) | 0.915 | 0.924 |

On the held-out test split (129 rows from 43 respondents) the final model reaches **0.915
accuracy** and 0.914 macro-F1. The full write-up is in [`docs/03-report/report.pdf`](docs/03-report/report.pdf).

## Layout

```
src/                  shared code: cleaning, features, splits, CV, metrics, final model
  data_exploration/   one notebook per exploration question
  methodology/        model screening, CV design, grid search, ensemble
  results/            validation comparison and the single test estimate
models/               training script for each model family
experiments/          scores of every experiment (no per-row predictions)
params/               the trained final model
scripts/              builds pred.py and the submission archives
tests/                smoke tests on synthetic data, NumPy-vs-scikit-learn equality tests
docs/                 final report and figures
pred.py               the submitted prediction script (NumPy and pandas only)
```

## Running the tests

The tests generate synthetic data and never touch real data:

```bash
pip install -r requirements.txt
```

```bash
python -m tests.smoke_test
```

```bash
python -m tests.test_all_models
```
