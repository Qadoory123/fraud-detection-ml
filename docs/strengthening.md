# Strengthening checks: tuning, calibration, stability, drift

These checks attack the weak points the first evaluation left open:
one fixed model configuration, uncalibrated scores, a single split
seed, no alert-budget reading, and no drift sensitivity. Everything
is measured by `python -m src.strengthening` and stored in
[reports/strengthening_summary.json](../reports/strengthening_summary.json).
Selection decisions use training data only; the test set was not
used to pick anything. Expect tens of minutes to reproduce, most of
it nested tuning.

## Nested tuning: no real gain, fixed configuration stays

Eight histogram gradient boosting configurations around the shipped
one (learning rate, iterations, leaves, minimum leaf size, L2, and
one without class weights) were tuned with nested cross-validation:
3 inner folds pick a configuration, 5 outer folds estimate the
tuning procedure honestly, and the fixed configuration runs through
the same outer folds for a paired comparison.

| Procedure | Outer-fold mean PR-AUC |
|---|---|
| Nested tuning | 0.853 +/- 0.029 |
| Fixed configuration | 0.852 +/- 0.032 |

The paired difference is +0.0007 with a standard error of 0.0029,
so tuning does not beat the fixed configuration beyond noise. The
inner folds chose the fixed configuration itself in 2 of 5 outer
folds, a slower learning rate in 2, and a faster one in 1. The
shipped model therefore stays the fixed configuration, and the
headline test numbers are unchanged. One clear signal did come out:
removing class weights collapses inner PR-AUC to 0.01 to 0.38
depending on fold, so the balanced weighting is load-bearing, not
decoration.

## Calibration: Platt scaling adopted in the demo

Raw scores are bimodal because of class-weighted training. Platt
scaling and isotonic regression were compared on out-of-fold
training scores with cross-fitting, so each calibrator is measured
on scores it was not fitted on:

| Scores | Brier | Log loss | Mean per-fold PR-AUC |
|---|---|---|---|
| Raw | 0.000381 | 0.005194 | 0.853 |
| Platt | 0.000379 | 0.002573 | 0.853 |
| Isotonic | 0.000381 | 0.002879 | 0.840 |

Platt scaling roughly halves log loss, slightly improves Brier, and
cannot change ranking because one shipped calibrator is a single
monotonic map (per-fold PR-AUC is identical; pooling five different
cross-fitted maps understates it, which the report records
separately). Isotonic loses ranking to ties. The demo now returns
the Platt-calibrated score, with the alert threshold mapped through
the same calibration (raw 0.873 becomes 0.685), so every alert
decision is identical to the evaluated rule. Preset scores move from
0.000000 / 0.943433 / 1.000000 to 0.000468 / 0.759995 / 0.999814.
Calibration improves what the number means; it does not fix the
2013 anonymised data underneath, and the fitted intercept varies
across cross-fitting folds, which the report records.

## Seed stability

The fixed configuration's 5-fold CV repeated under four split
seeds gives seed means of 0.860, 0.860, 0.852 and 0.853 (mean
0.856, standard deviation of seed means 0.004). The reported 0.853
is at the low end of that range, not a lucky seed. Individual folds
still range widely (all-fold standard deviation 0.040), which is
what 75 or so fraud rows per fold does to any estimate.

## Alert budgets

A fraud team reviews a queue, not a threshold. Ranking by score:

| Alerts reviewed | Out-of-fold (378 fraud) | Test (95 fraud) |
|---|---|---|
| Top 50 | 50 caught, precision 1.000 | 49 caught, precision 0.980 |
| Top 100 | 100 caught, precision 1.000 | 77 caught, precision 0.770 |
| Top 200 | 199 caught, precision 0.995 | 80 caught, precision 0.400 |

The top of the ranking is very clean, and recall saturates fast:
reviewing 200 test alerts catches only 3 more fraud than reviewing
100. The remaining fraud scores down among legitimate transactions,
which matches the threshold analysis in
[docs/evaluation.md](evaluation.md).

## Drift and perturbation sensitivity

Refitting on the first H hours and scoring the remaining hours:

| Train window | PR-AUC on the rest |
|---|---|
| First 24h | 0.778 |
| First 30h | 0.735 |
| First 36h | 0.794 |
| First 42h | 0.755 |

There is no clean trend, because each row changes both the training
window and the evaluation window inside the same 48 hours. The
honest reading is that time-split performance sits around 0.74 to
0.79, below the random-split estimate, and two days of data cannot
support a real drift or retraining claim.

Perturbing test features with Gaussian noise scaled to each
feature's standard deviation moves PR-AUC from 0.826 to 0.810 at
0.05 standard deviations, 0.829 at 0.1 (noise, not an improvement),
and 0.796 at 0.25. Doubling every amount gives 0.823. The model is
not brittle to small input changes, which is a robustness check,
not evidence about new fraud patterns.

## External synthetic check: skipped, on purpose

A Sparkov synthetic pipeline check was considered and skipped. The
canonical dataset is CC0 on Kaggle but needs an account to
download, and the Hugging Face mirrors checked state no licence or
provenance on their own pages, so none is a clean source to build
a public repo on. Generating fresh data with the MIT-licensed
Sparkov generator remains possible, but synthetic metrics would
still say nothing about real fraud, so the effort went into the
checks above instead. The dataset comparison in
[docs/limitations.md](limitations.md) stands.
