# Fraud Detection with Machine Learning

A credit card fraud classifier built with scikit-learn, designed around
the two things that make fraud detection hard: extreme class imbalance
and evaluation that does not leak. Fully free: open data, open source
libraries, no paid APIs.

**Status: in progress.** Data loading, exploratory analysis, the
preprocessing protocol and model selection by cross-validation are
done and reproducible from this repo. Final evaluation on the
untouched test set and time holdout, then a live demo, are next, in
that order. The only performance numbers so far are cross-validation
estimates from inside the training set, labelled as such below.

## The problem in one number

The dataset holds 284,807 transactions, of which 492 are fraud
(0.173%, about 1 fraud per 578 legitimate transactions). A classifier
that calls everything legitimate scores 99.83% accuracy and catches
nothing, so this project evaluates with precision, recall, F1, ROC-AUC
and PR-AUC instead of accuracy.

![Class balance](figures/class_balance.png)

## Dataset

Credit Card Fraud Detection data from Worldline and the Machine
Learning Group of the Universite Libre de Bruxelles (ULB): European
cardholder transactions over two days in September 2013, downloaded
from OpenML (dataset `creditcard`, id 1597). Features `V1` to `V28` are
anonymised PCA components; `Time` and `Amount` are untransformed;
`Class` is the target. Licence, citation and limitations are in
[data/SOURCES.md](data/SOURCES.md). The raw data is not committed here;
the code downloads it on first run and checks its shape and class
counts before using it.

Two honest limits: the model can only score transactions in this exact
PCA feature space, not raw transactions from another bank, and two
days of 2013 data say nothing about present-day fraud patterns.

## What the exploratory analysis found

All numbers below are measured by `python -m src.eda` and stored in
[reports/eda_summary.json](reports/eda_summary.json).

| Check | Result |
|---|---|
| Rows / columns | 284,807 / 31 |
| Fraud / legitimate | 492 / 284,315 (0.173% fraud) |
| Missing or infinite values | 0 |
| Exact duplicate rows | 1,081 (19 of them fraud), no conflicting labels |
| Time span | 48.0 hours |
| Median amount, legitimate / fraud | 22.00 / 9.25 |
| Mean amount, legitimate / fraud | 88.29 / 122.21 |
| Highest hourly fraud rate | 2.05% in hour 26 (36 fraud in 1,752 transactions) |

Points that shape the modelling:

- **Duplicates must be handled before splitting.** 1,081 exact
  duplicate rows would otherwise leak identical transactions across
  train and test and inflate scores.
- **Fraud concentrates in quiet hours.** The fraud rate peaks at
  2.05% in a low-volume night hour, more than ten times the overall
  rate, so time of day carries signal and a time-based holdout is a
  stricter test than a random split.
- **Amount alone is weak.** Fraud has a lower median amount but a
  higher mean and a heavier upper tail than legitimate transactions.
- **Several PCA features separate strongly.** By standardised mean
  difference, V14 (-2.26), V4 (2.01), V11 (1.88) and V12 (-1.87)
  differ most between classes. This ranking is descriptive only and
  will not be used for feature selection outside cross-validation.

![Fraud rate over time](figures/fraud_over_time.png)

![Amount by class](figures/amount_by_class.png)

![Feature separation](figures/feature_separation.png)

## Preprocessing protocol

Measured by `python -m src.preprocess` and stored in
[reports/preprocessing_summary.json](reports/preprocessing_summary.json).
Full reasoning is in [docs/preprocessing.md](docs/preprocessing.md).

- **Duplicates removed before splitting:** 1,081 exact duplicate rows
  (19 fraud) removed, leaving 283,726 rows and 473 fraud.
- **32 features:** `V1` to `V28` unchanged, plus `amount_log1p`,
  `amount_is_zero`, and a sine/cosine pair for time of day. Raw `Time`
  and `Amount` are dropped. Feature engineering is row by row, so it
  cannot leak across a split.
- **Main split:** stratified 80/20, seed 42. Train 226,980 rows with
  378 fraud, test 56,746 rows with 95 fraud.
- **Time holdout:** train on the first 36 hours (191,528 rows, 359
  fraud), test on the final 12 hours (92,198 rows, 114 fraud). This is
  the stricter check, since a real model predicts the future.
- **Scaling fitted on train only**, verified in the report.
- **Imbalance handled with class weights from training labels only**
  (fraud weight 300.24 on the main split). No resampling and no SMOTE,
  so the test set keeps the real fraud rate.
- **Leakage check:** 0 identical rows shared between train and test in
  either protocol.

Design decisions and pitfalls are written up in
[docs/research.md](docs/research.md).

## Models and cross-validation

Measured by `python -m src.models` and stored in
[reports/model_cv_summary.json](reports/model_cv_summary.json).
Full reasoning is in [docs/models.md](docs/models.md).

Four candidates were compared with 5-fold stratified cross-validation
inside the training set only (226,980 rows, 378 fraud). The test set
and time holdout were not touched. Selection metric is mean PR-AUC
(average precision), because at a 0.17% fraud rate accuracy and
ROC-AUC both flatter a model. Each model ran one fixed configuration,
with class weights for the imbalance and no resampling.

| Model | CV PR-AUC | CV ROC-AUC | Precision @0.5 | Recall @0.5 |
|---|---|---|---|---|
| Dummy (prior) | 0.0017 | 0.500 | 0.000 | 0.000 |
| Logistic regression | 0.739 +/- 0.025 | 0.979 | 0.058 | 0.907 |
| Random forest | 0.834 +/- 0.036 | 0.960 | 0.922 | 0.770 |
| Histogram gradient boosting | **0.853 +/- 0.032** | 0.977 | 0.927 | 0.825 |

Histogram gradient boosting was selected and refitted on the full
training set. Two honest caveats: its lead over random forest (0.019)
is smaller than the fold-to-fold noise, so the data does not prove it
better, and a best-of-four cross-validation number is slightly
optimistic. Final numbers come from the untouched test set and time
holdout. Note also that logistic regression has the best ROC-AUC and
the worst PR-AUC of the real models, which is exactly why PR-AUC is
the selection metric here.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.eda
python -m src.preprocess
python -m src.models
```

`python -m src.models` runs the full cross-validation. The random
forest folds are the slow part, so expect several minutes. It writes
the measured summary to `reports/model_cv_summary.json` and the
fitted selected model to `models/` (gitignored).

The first run downloads the dataset (about 73 MB) into `data/raw/`.
Tests use a small synthetic frame and need no download:

```bash
pip install -r requirements-dev.txt
pytest
```

## Licence

Code is MIT licensed, see [LICENSE](LICENSE). The dataset keeps its
own licence, see [data/SOURCES.md](data/SOURCES.md).
