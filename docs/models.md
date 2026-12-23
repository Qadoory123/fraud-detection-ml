# Candidate models and cross-validation

This document records the decisions in `src/models.py` and the
measured numbers from `reports/model_cv_summary.json`, produced by
running `python -m src.models` on the real dataset.

## Protocol

- **Cross-validation stays inside the training set.** Candidates are
  compared with 5-fold stratified cross-validation (shuffle seed 42)
  on the stratified training set only: 226,980 rows, 378 fraud. The
  stratified test set and the time holdout are not read at this stage.
  They stay reserved for final evaluation, so the numbers below are
  model-selection estimates, not final performance claims.
- **Pipelines enforce the fold boundary.** Each candidate is a
  scikit-learn pipeline, so the scaler in the logistic regression
  pipeline is fitted on each training fold only.
- **Selection metric is PR-AUC** (average precision), averaged over
  folds. At a 0.17% fraud rate, accuracy and ROC-AUC both flatter a
  model; PR-AUC is the metric that stays informative when positives
  are rare. Precision, recall and F1 at the default 0.5 threshold are
  reported for context only. The operating threshold is a separate
  decision, studied later from out-of-fold probabilities, never from
  the test set.
- **No grid search.** Each model runs one fixed, sensible
  configuration. Searching many configurations on the same
  cross-validation used for selection would overstate the winner, and
  with 378 fraud rows in training, fold-to-fold noise is larger than
  most tuning gains.
- **Imbalance is handled with class weights** in every candidate, per
  the preprocessing protocol. No resampling anywhere.

## Candidates

| Model | Settings | Why it is here |
|---|---|---|
| Dummy (prior) | Predicts the training fraud rate for every row | The floor. Its PR-AUC is about the fraud prevalence, which shows what "no signal" looks like |
| Logistic regression | StandardScaler in-pipeline, balanced class weights, default regularisation | The linear baseline. Fast, interpretable, and the model to beat before reaching for trees |
| Random forest | 200 trees, max depth 16, min samples per leaf 2, balanced subsample weights | Captures non-linear interactions. Depth is capped so trees cannot memorise single transactions, which also keeps fit time and model size manageable |
| Histogram gradient boosting | 300 iterations, learning rate 0.1, max 31 leaves, min samples per leaf 20, balanced class weights, early stopping off | Usually the strongest tabular model in scikit-learn, and fast on 227k rows. Early stopping is off so every fold trains the same fixed configuration |

## Measured cross-validation results

Mean over 5 folds, plus/minus one standard deviation across folds.
Full per-fold numbers are in `reports/model_cv_summary.json`.

| Model | PR-AUC | ROC-AUC | Precision @0.5 | Recall @0.5 | F1 @0.5 | Mean fit time |
|---|---|---|---|---|---|---|
| Dummy (prior) | 0.0017 | 0.500 | 0.000 | 0.000 | 0.000 | under 0.1s |
| Logistic regression | 0.739 +/- 0.025 | 0.979 | 0.058 | 0.907 | 0.109 | 1.9s |
| Random forest | 0.834 +/- 0.036 | 0.960 | 0.922 | 0.770 | 0.837 | 130s |
| Histogram gradient boosting | **0.853 +/- 0.032** | 0.977 | 0.927 | 0.825 | 0.872 | 13s |

Selected model: **histogram gradient boosting**, by mean CV PR-AUC.

Reading the table honestly:

- **The gap between the two tree models is inside the noise.**
  Histogram gradient boosting leads random forest by 0.019 PR-AUC,
  less than either model's fold-to-fold standard deviation (0.032
  and 0.036). It is selected because a choice has to be made and it
  also fits about ten times faster, not because the data proves it
  better. Fold 3 was the hardest fold for every model.
- **ROC-AUC flatters logistic regression.** It has the highest
  ROC-AUC (0.979) and the lowest PR-AUC of the real models (0.739).
  With fraud this rare, ROC-AUC mostly measures how well legitimate
  transactions are ranked, which is not the hard part.
- **The 0.5 threshold means different things per model.** Balanced
  class weights shift logistic regression probabilities upward, so at
  0.5 it flags far too much: recall 0.907 at precision 0.058. The
  tree models' probabilities sit closer to the real fraud rate, so
  0.5 is a reasonable operating point for them (precision about 0.93,
  recall 0.77 to 0.83). This is why threshold choice gets its own
  analysis instead of inheriting 0.5.
- **These are selection estimates.** The winning number is the best
  of four on the same folds, so it is slightly optimistic as an
  estimate of unseen-data performance. The untouched test set and
  time holdout give the honest final numbers.

## What happens next

The selected model is refitted on the full training set and saved to
`models/` (gitignored, reproducible with `python -m src.models`).
Out-of-fold probabilities for every candidate are saved alongside it.
Final evaluation, threshold analysis and figures come next, using the
untouched stratified test set and the time holdout.
