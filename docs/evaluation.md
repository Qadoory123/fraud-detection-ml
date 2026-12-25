# Final evaluation

This document records the decisions in `src/evaluate.py` and the
measured numbers from `reports/evaluation_summary.json`, produced by
running `python -m src.evaluate` on the real dataset. The model being
evaluated is the histogram gradient boosting classifier selected by
cross-validation in [models.md](models.md).

## Protocol

- **The test set is used once, for the selected model only.** The
  model is refitted on the stratified training set (226,980 rows, 378
  fraud) and evaluated on the stratified test set (56,746 rows, 95
  fraud), which played no part in preprocessing decisions, model
  selection or threshold choice. The other candidates are not scored
  on the test set: reporting the best of four test scores would turn
  the test set into a second selection set.
- **The time holdout is a separate fit.** The same configuration is
  refitted on the first 36 hours only (191,528 rows, 359 fraud) and
  evaluated on the final 12 hours (92,198 rows, 114 fraud).
  Evaluating the stratified model on the final 12 hours would leak,
  because its random training split contains rows from those hours.
- **Thresholds are fixed before test data is touched.** They come from
  out-of-fold probabilities inside the stratified training set:
  `best_f1` (0.873) maximises out-of-fold F1, and `high_recall`
  (3.8e-07) is the best out-of-fold precision subject to out-of-fold
  recall of at least 0.90. The default 0.5 is reported alongside. The
  same thresholds are applied unchanged to the time holdout, which
  also tests whether the operating point transfers to a model trained
  on the past.
- **Intervals, not just point estimates.** With 95 and 114 fraud rows
  in the two evaluation sets, headline metrics carry stratified
  bootstrap 95% confidence intervals (1,000 resamples, fraud and
  legitimate rows resampled separately so the fraud count stays at
  its real value, seed 42).

## Measured results

Ranking quality, threshold-free:

| Evaluation set | Rows | Fraud | PR-AUC | PR-AUC 95% CI | ROC-AUC |
|---|---|---|---|---|---|
| Stratified test | 56,746 | 95 | 0.826 | 0.748 to 0.898 | 0.975 |
| Time holdout (final 12h) | 92,198 | 114 | 0.794 | 0.726 to 0.860 | 0.969 |

At the chosen threshold of 0.873:

| Evaluation set | Precision | Recall | F1 | Caught | False alerts | Missed |
|---|---|---|---|---|---|---|
| Stratified test | 0.973 | 0.758 | 0.852 | 72 of 95 | 2 | 23 |
| Time holdout | 0.942 | 0.711 | 0.810 | 81 of 114 | 5 | 33 |

False alerts run at 0.35 per 10,000 legitimate transactions on the
stratified test and 0.54 per 10,000 on the time holdout. The alert
rate is 0.13% and 0.09% of all transactions respectively.

![Precision-recall and ROC curves](../figures/evaluation_curves.png)

![Confusion matrices](../figures/confusion_matrices.png)

## Reading the numbers honestly

- **The test PR-AUC (0.826) is below the cross-validation estimate
  (0.853), and that is expected.** The cross-validation number was
  the best of four models on the same folds, so it was slightly
  optimistic, and the test interval (0.748 to 0.898) comfortably
  contains it. With 95 fraud rows, the interval is the honest answer,
  not the third decimal place.
- **Predicting the future is harder than predicting a random sample.**
  The time holdout PR-AUC is 0.794 against 0.826 on the stratified
  test, and recall at the same threshold drops from 0.758 to 0.711.
  The intervals overlap, so the gap is suggestive rather than proven,
  but the direction matches what the hourly fraud-rate pattern in the
  exploratory analysis warned about. A deployed version would need
  retraining as new labelled data arrives, which two days of data
  cannot simulate.
- **Scores are extremely bimodal, so the exact threshold barely
  matters in the middle range.** Almost every transaction scores near
  0 or near 1. Moving the threshold from 0.873 down to 0.5 changes
  the stratified test result by one extra caught fraud and one extra
  false alert (precision 0.961, recall 0.768, F1 0.854). The
  out-of-fold F1 difference between the two thresholds was 0.002.
  Anyone tuning a threshold in this range on test data would be
  fitting noise.
- **Recall past about 0.83 is bought at a brutal price.** The
  remaining fraud scores sit near zero, mixed in with legitimate
  transactions. Reaching 0.90 recall on out-of-fold data required a
  threshold of 3.8e-07, flagging 3,448 training transactions at
  precision 0.099. Applied to the test set it caught 83 of 95 fraud
  (recall 0.874, still short of 0.90) with 1,052 false alerts, and
  on the time holdout 100 of 114 with 3,632 false alerts. That
  operating point is reported as a warning, not a recommendation:
  whether it is ever worth it depends on the cost of a missed fraud
  against the cost of reviewing an alert, which this dataset does
  not contain. F1 is a compromise between the two, not a business
  optimum.

![Threshold trade-off](../figures/threshold_analysis.png)

- **Calibration is coarse because the scores are bimodal.** Mean
  predicted probability is 0.00134 on the test set against a fraud
  rate of 0.00167, and the Brier score is 0.000429 (always predicting
  the prevalence gives about 0.00167). The top bin (score above 0.9)
  holds 74 transactions of which 72 are fraud, close to its mean
  predicted 0.998. But the middle bins hold single-digit counts, so
  the calibration curve there is mostly noise, and a score of 0.87
  should be read as "very likely fraud", not as a precise 87%
  probability. Expected calibration error is 0.000431 on the test set
  and 0.000382 on the time holdout, dominated by the huge near-zero
  bin.

![Calibration](../figures/calibration_curve.png)

- **Missed fraud is not obviously small fraud.** At the chosen
  threshold on the stratified test, caught fraud has median amount
  34.30 and missed fraud 2.22, and the model catches 74.2% of the
  total fraud amount. On the time holdout the medians reverse (4.69
  caught, 12.31 missed) and 66.2% of fraud amount is caught. With
  23 and 33 missed fraud rows, neither pattern is reliable. The two
  false alerts on the test set are both large transactions (median
  amount 12,900.53), which is worth knowing before anyone blocks
  transactions automatically on this score.
- **V14 dominates the model.** Permutation importance on the test set
  (drop in PR-AUC when a feature is shuffled, descriptive only and
  not used to change the model) puts V14 first by a wide margin
  (0.208), then V4 (0.046) and V12 (0.021), matching the separation
  ranking from exploratory analysis. The engineered features
  contribute a little: `time_of_day_sin` 0.009 and `amount_log1p`
  0.007. Because V1 to V28 are anonymised PCA components, this says
  where the signal sits, not what it means.

![Permutation importance](../figures/permutation_importance.png)

## Limits of this evaluation

- One dataset, two days, September 2013, one card portfolio. Nothing
  here measures performance on present-day fraud or another bank's
  transactions, and the PCA feature space means the model cannot
  score raw transactions from anywhere else.
- The evaluation sets hold 95 and 114 fraud rows. Every interval
  above reflects that; differences smaller than the intervals should
  not be argued over.
- No cost model. Precision, recall and F1 describe the trade-off;
  choosing an operating point for real use needs the cost of a missed
  fraud and the cost of a false alert, including customer impact.
- Thresholds were chosen on out-of-fold predictions from five
  fold-models, then applied to a model refitted on all training data.
  That is standard practice and leaks nothing, but the refitted
  model's score distribution is not identical to the out-of-fold one,
  which is part of why the high-recall point missed its 0.90 target
  on test data.
