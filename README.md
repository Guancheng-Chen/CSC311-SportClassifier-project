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

## How a messy answer gets cleaned

Survey answers are typed by people, so the same thing arrives in a dozen spellings. Every answer
goes through the same four steps before a model sees it (`src/clean.py`, then `src/features.py`).
The examples in the picture are made up; the steps are the real ones.

<p align="center">
  <img src="docs/figs/readme_cleaning_pipeline.png" width="760" alt="Hand-drawn flowchart of the cleaning pipeline: tidy the text, turn non-answers into missing values, convert each kind of answer with its own rules, then learn scales and vocabularies from the training rows only, giving 529 numbers per survey response">
</p>

## Results

The final model classifies **91.5% of held-out responses correctly** (118 of 129, from 43
respondents the model never saw), against a 33.3% chance rate — and cross-validation predicted
exactly that: 91.5% over 15 grouped folds.

<p align="center">
  <img src="docs/figs/readme_test_confusion.png" width="430" alt="Confusion matrix on the held-out test set: 42 of 43 Baseball, 39 of 43 Basketball and 37 of 43 Soccer responses are correct">
</p>

| | Precision | Recall | F1 |
|---|---|---|---|
| Baseball | 0.93 | 0.98 | 0.95 |
| Basketball | 0.91 | 0.91 | 0.91 |
| Soccer | 0.90 | 0.86 | 0.88 |
| **Macro average** | | | **0.91** |

### Where the accuracy comes from

Each kind of answer carries part of the signal. The free-text answers alone reach 87.8%, and
combining all three groups, each with the model family that suits it, reaches 91.5%.

![Cross-validation accuracy from chance, through each feature group alone, to the stacked ensemble](docs/figs/readme_accuracy_ladder.png)

### Every model was tuned on the same folds

All three families were tuned on the same 15 folds grouped by respondent, so their scores are
directly comparable. They land within about one percentage point of each other, and the stacked
ensemble has the highest cross-validation accuracy.

| Model | CV accuracy (15 grouped folds) | Validation accuracy |
|---|---|---|
| Softmax regression | 0.909 | 0.902 |
| Naive Bayes | 0.905 | 0.902 |
| Gradient boosting | 0.904 | 0.932 |
| **Stacked ensemble (final)** | **0.915** | 0.924 |

![Training and cross-validation accuracy across each hyperparameter, with the chosen value marked](docs/figs/validation_curves.png)

### Which answers matter

Trained on one question at a time, the colour, music and song questions are the most
informative; every question beats chance on its own.

![Cross-validation accuracy of each question alone, and the 15 most informative single features](docs/figs/signal_per_question.png)

### Evaluated without leakage

- Each respondent answered once per sport, so all splits and folds keep a respondent's three rows
  together — the model is always scored on people it has not seen.
- The test split was set aside before any exploration and read exactly once, after the final model
  was frozen.
- The submitted `pred.py` uses only NumPy and pandas, and the tests check that its predictions
  match scikit-learn exactly.

The full write-up is in [`docs/03-report/report.pdf`](docs/03-report/report.pdf). The two summary
figures above are drawn from the saved scores by `scripts/make_readme_figures.py`.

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
