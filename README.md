# Fraud Detection with Machine Learning

A credit card fraud classifier built with scikit-learn, designed around
the two things that make fraud detection hard: extreme class imbalance
and evaluation that does not leak. Fully free: open data, open source
libraries, no paid APIs.

**Status: complete.** Data loading, exploratory analysis, the
preprocessing protocol, model selection by cross-validation, final
evaluation on the untouched test set and time holdout, a
cost-sensitive reading of the alert threshold, nested tuning and
calibration checks, and a live demo of
the fitted model are done and reproducible from this repo.
Cross-validation numbers below are labelled as selection estimates;
the final evaluation section holds the measured test results.

> **Read this first:** the data is real but old and anonymised.
> European cardholder transactions over **two days in September
> 2013**, with features `V1` to `V28` as PCA components. Results
> describe that dataset, not present-day fraud, and the model
> cannot score a real bank transaction. [docs/limitations.md](docs/limitations.md)
> collects every weak point, including the newer datasets checked
> and why they were not used.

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
optimistic. Final numbers from the untouched test set and time
holdout are in the next section. Note also that logistic regression
has the best ROC-AUC and the worst PR-AUC of the real models, which
is exactly why PR-AUC is the selection metric here.

## Final evaluation

Measured by `python -m src.evaluate` and stored in
[reports/evaluation_summary.json](reports/evaluation_summary.json).
Full reasoning, calibration, error analysis and limits are in
[docs/evaluation.md](docs/evaluation.md).

The selected histogram gradient boosting model was refitted on the
training set and evaluated once on the untouched stratified test set.
The time holdout refits the same configuration on the first 36 hours
only and evaluates on the final 12 hours, since the stratified model
has seen rows from those hours. Alert thresholds were fixed from
out-of-fold probabilities inside the training set before either
evaluation set was touched: the best-F1 threshold is 0.873. Only the
selected model was scored on test data, so the test set was not used
to pick a winner. Intervals are stratified bootstrap 95% confidence
intervals, because the evaluation sets hold only 95 and 114 fraud
rows.

| Evaluation set | PR-AUC (95% CI) | ROC-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Stratified test (56,746 rows, 95 fraud) | 0.826 (0.748 to 0.898) | 0.975 | 0.973 | 0.758 | 0.852 |
| Time holdout, final 12h (92,198 rows, 114 fraud) | 0.794 (0.726 to 0.860) | 0.969 | 0.942 | 0.711 | 0.810 |

Precision, recall and F1 are at the chosen 0.873 threshold. In plain
counts that is 72 of 95 fraud caught with 2 false alerts on the
stratified test, and 81 of 114 caught with 5 false alerts on the
time holdout: 0.35 and 0.54 false alerts per 10,000 legitimate
transactions.

Three honest readings. The test PR-AUC sits below the
cross-validation estimate (0.853), as expected for a best-of-four
selection number, and its interval contains that estimate.
Predicting the final 12 hours from the first 36 is harder than the
random split, though the intervals overlap. And recall past about
0.83 is expensive: the remaining fraud scores near zero among
legitimate transactions, so forcing 0.90 recall on out-of-fold data
needed a threshold of 3.8e-07 at precision 0.099, which on the test
set meant 1,052 false alerts and still only 0.874 recall. Choosing
a real operating point needs the cost of a missed fraud against the
cost of a false alert, which this dataset does not contain.

![Precision-recall and ROC curves](figures/evaluation_curves.png)

![Confusion matrices](figures/confusion_matrices.png)

![Threshold trade-off](figures/threshold_analysis.png)

![Permutation importance](figures/permutation_importance.png)

## Limitations and what a threshold costs

The full audit is in [docs/limitations.md](docs/limitations.md). The
short version:

- **Old, narrow, anonymised data.** Two days in September 2013, one
  European card portfolio, PCA features with no real-world meaning,
  and no external validation set. Newer options were checked:
  IEEE-CIS (real, 2017 to 2018, but competition terms and Kaggle
  sign-in), Sparkov and IBM TabFormer (readable features but fully
  synthetic, so their metrics would say nothing about real fraud).
  No newer real, openly licensed card-fraud dataset exists to switch
  to, which is why this one stays, with its limits stated.
- **Selection and scores.** The winning margin over random forest
  (0.019 PR-AUC) is within fold noise. Nested tuning of the winner
  (8 configurations, inner folds tune, outer folds estimate) gave
  0.853 against 0.852 for the fixed configuration, a paired
  difference of +0.0007 with standard error 0.0029, so the fixed
  configuration stays. Raw scores are bimodal (99.83% of test rows
  below 0.001); the demo returns Platt-calibrated scores fitted on
  out-of-fold data, which roughly halves cross-fitted log loss
  (0.005194 to 0.002573) without changing ranking or alert
  decisions. Seed stability, alert budgets and drift sensitivity
  are in [docs/strengthening.md](docs/strengthening.md).
- **Recall has a price.** At the chosen threshold 23 of 95 test
  fraud are missed. `python -m src.cost_analysis` prices the
  measured thresholds in false-alert units
  ([reports/cost_analysis_summary.json](reports/cost_analysis_summary.json)):
  on out-of-fold training counts, the plain 0.5 threshold is cheaper
  than the best-F1 threshold once a missed fraud costs more than
  1.75 false alerts, and the high-recall threshold only pays above
  about 94x (about 106x against 0.5), while raising roughly 170
  times as many alerts. F1 alone hides that choice; the real ratio
  is a business number this dataset does not contain.

## Live demo

**Live demo:** https://fraud-detection-ml-pn8n.onrender.com

A small FastAPI service scores one transaction at a time with the
fitted model, returning a Platt-calibrated score against the fixed
0.685 alert threshold (the evaluated raw-score threshold 0.873
mapped through the same calibration, so alerts are unchanged). The page
starts from three example patterns (class medians from the training
set, plus their synthetic midpoint; no individual dataset row is
included) and lets you edit the amount, hour and anonymised
`V1` to `V28` values. Measured preset scores: legitimate median
0.000468 (no alert), halfway mix 0.759995 (alert), fraud median
0.999814 (alert). Nothing submitted is stored.

The honest limit is the feature space: the demo scores patterns in
this dataset's anonymised PCA components, and there is no way to turn
a real bank transaction into them, so it demonstrates the trained
model rather than checking real transactions. The score is
Platt-calibrated on out-of-fold training scores, which improves
what the number means without fixing the old anonymised data.
Design, model provenance and limits are in
[docs/demo.md](docs/demo.md).

Run it locally:

```bash
pip install -r requirements-demo.txt
uvicorn src.web:app --reload
```

Then open http://127.0.0.1:8000. The demo uses a slim dependency set
with scikit-learn pinned to the version the committed model
(`demo/model.joblib`, SHA-256 in `demo/model_card.json`) was fitted
with. Deployment is a free Render web service defined in
`render.yaml`; the free tier sleeps when idle, so the first request
can take up to about a minute.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.eda
python -m src.preprocess
python -m src.models
python -m src.evaluate
python -m src.cost_analysis
python -m src.strengthening
```

`python -m src.models` runs the full cross-validation. The random
forest folds are the slow part, so expect several minutes. It writes
the measured summary to `reports/model_cv_summary.json` and the
fitted selected model to `models/` (gitignored).
`python -m src.evaluate` recomputes the selected model's out-of-fold
probabilities, refits it, and writes
`reports/evaluation_summary.json` plus the evaluation figures; expect
a few minutes.

`python -m src.cost_analysis` needs no download: it prices the
measured thresholds from `reports/evaluation_summary.json` and
writes `reports/cost_analysis_summary.json`.
`python -m src.strengthening` reruns nested tuning, calibration,
seed stability, alert budgets and drift sensitivity into
`reports/strengthening_summary.json`; expect tens of minutes.

The first run downloads the dataset (about 73 MB) into `data/raw/`.
Tests use a small synthetic frame and need no download, and run in
CI on every push with a ruff lint gate (`.github/workflows/tests.yml`):

```bash
pip install -r requirements-dev.txt
pytest
```

## Licence

Code is MIT licensed, see [LICENSE](LICENSE). The dataset keeps its
own licence, see [data/SOURCES.md](data/SOURCES.md).
