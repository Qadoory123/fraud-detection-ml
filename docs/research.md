# Research notes: dataset choice and modelling plan

## Goal

Build a fraud classifier that is honest about the two things that make
fraud detection hard: extreme class imbalance and evaluation that does
not leak. Everything is free: open data, open source libraries, no paid
APIs or hosting.

## Dataset options considered

| Option | Licence | Notes | Decision |
|---|---|---|---|
| ULB credit card fraud via OpenML (id 1597) | OpenML lists "Public"; original Kaggle listing ODbL / DbCL 1.0 | Real transactions, 284,807 rows, 492 fraud, anonymised PCA features, downloadable without an account | **Chosen** |
| Sparkov synthetic card transactions (Kaggle) | CC0 | Synthetic, richer raw features (merchant, location), but Kaggle download needs an account and synthetic patterns are easier than real fraud | Backup only |
| IEEE-CIS Fraud Detection (Kaggle) | Competition terms, redistribution restricted | Rich features, but licence does not suit a public repo | Rejected |

The ULB set is the standard benchmark for imbalanced classification.
Its weakness is also clear: `V1` to `V28` are PCA components of
undisclosed features, so the model only works inside this feature
space, and the data is two days from September 2013. Both limits are
stated in the README rather than hidden.

## Pitfalls this project is designed around

1. **Accuracy is meaningless.** Predicting "legitimate" for everything
   scores about 99.83% while catching zero fraud. Evaluation will use
   precision, recall, F1, ROC-AUC and especially PR-AUC (average
   precision), which stays informative when positives are rare.
2. **Leakage through preprocessing.** Scaling, resampling (SMOTE or
   undersampling) and feature selection must be fitted inside each
   training fold only, never on the whole dataset before splitting.
   Pipelines will enforce this.
3. **Duplicate rows across splits.** Exact duplicates exist in this
   dataset. If copies of the same transaction land in both train and
   test, scores inflate. Duplicates will be removed or grouped before
   splitting, and the count reported.
4. **Random splits flatter the model.** Transactions are time-ordered.
   A time-based holdout (train on the earlier part, test on the later
   part) will be reported alongside stratified cross-validation as the
   stricter check.
5. **Threshold choice is a business decision.** A default 0.5 cut-off
   is arbitrary under imbalance. Threshold analysis will show the
   precision/recall trade-off so the operating point is chosen, not
   inherited.
6. **Class weighting vs resampling.** Both will be compared rather than
   assumed; resampling changes the training distribution and can hurt
   probability calibration, which matters if scores are used to rank
   cases for review.

## Modelling plan

- Baselines first: always-legitimate, then logistic regression.
- Candidates: logistic regression with class weights, random forest,
  histogram gradient boosting. All from scikit-learn, all free.
- Validation: stratified cross-validation for model comparison, plus a
  final time-based holdout that is touched once.
- Reporting: precision, recall, F1, ROC-AUC, PR-AUC, confusion matrix
  at the chosen threshold, and figures generated from measured results
  only.

## Demo plan

A small web app that scores a transaction vector and returns a fraud
probability, with example transactions taken from the held-out set so
the demo shows real model behaviour. Free hosting only; if no clean
free option works, the app still runs locally with one command.
