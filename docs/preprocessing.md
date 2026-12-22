# Preprocessing and feature protocol

This document records the decisions in `src/preprocess.py` and the
measured numbers from `reports/preprocessing_summary.json`, produced
by running `python -m src.preprocess` on the real dataset. No model
has been trained yet, so there are no performance claims here.

## Order of operations

1. **Deduplicate first.** 1,081 exact duplicate rows (19 of them
   fraud) are removed before any split, leaving 283,726 rows and 473
   fraud. Identical rows on both sides of a split are leakage.
2. **Engineer features row by row.** Nothing looks at other rows, so
   this step cannot leak across a split.
3. **Split.** Two protocols, answering different questions (below).
4. **Scale with train only.** `StandardScaler` is fitted on training
   rows and then applied to test. Tree models can use the unscaled
   features; scaling matters for logistic regression.
5. **Weight classes from train only.** Balanced class weights come
   from the training labels. There is no resampling anywhere: no
   SMOTE before splitting (synthetic points derived from test rows
   would leak) and no resampling of test data (the test set must keep
   the real fraud rate or precision numbers become fiction).

## Features (32)

- `V1` to `V28`: anonymised PCA components, passed through unchanged.
  Inventing interactions between them would have no defensible
  meaning, since nobody outside the data owner knows what they are.
- `amount_log1p`: log of amount plus one. Amount is heavily
  right-skewed (median 22, maximum 25,691 after deduplication), so
  the raw value would dominate distance and linear models.
- `amount_is_zero`: zero-amount transactions exist in both classes
  (1,808 rows, 25 of them fraud after deduplication).
- `time_of_day_sin`, `time_of_day_cos`: the daily cycle as a cyclic
  pair. Raw elapsed `Time` is dropped so a model cannot memorise the
  split period. Caveat: the phase is relative to the first
  transaction in the dataset, because true clock times are not
  published, so these features only mean something inside this
  dataset. The demo later has to respect that.

## The two splits

**Stratified split (main protocol).** Random 80/20 split, seed 42,
stratified on the label. Train: 226,980 rows, 378 fraud (0.1665%).
Test: 56,746 rows, 95 fraud (0.1674%). Model selection will use
cross-validation inside the training side; the test side stays
untouched until final evaluation.

**Time holdout (secondary, stricter).** Train on the first 36 hours
(191,528 rows, 359 fraud, 0.1874%), test on the final 12 hours
(92,198 rows, 114 fraud, 0.1236%). A deployed model always predicts
the future from the past, and the fraud rate clearly drifts over the
48 hours, so this split is the honest stress test. Its rows overlap
with the stratified split, so the two protocols are reported
separately and never mixed.

## Imbalance handling

For the stratified training set, the balanced fraud class weight is
300.24 against 0.50 for legitimate, and `scale_pos_weight` (the
gradient boosting form) is 599.48. For the time holdout training set
the same numbers are 266.75 and 532.50. These are computed from
training labels only and recorded in the summary report.

Class weighting was chosen over resampling because it changes the
loss, not the data: no synthetic transactions, no discarded
legitimate rows, and nothing fitted on test information. If a later
experiment tries SMOTE, it has to live inside the cross-validation
fold pipeline so synthetic points are made from training folds only.

## Leakage checks (measured)

For both splits, the report verifies:

- identical feature-plus-label rows shared by train and test: 0;
- scaler mean equals the training mean exactly;
- scaled training features have mean 0 and standard deviation 1.

The tests in `tests/test_preprocess.py` pin the same rules on a small
synthetic frame, including that feature engineering is row by row and
that the scaler mean differs from the full-data mean.
