# Limitations, dataset choice and the cost of a threshold

This document collects the weak points of the project in one place,
including the ones that cannot be fixed with this dataset. Numbers
come from the committed reports in `reports/`; the cost analysis is
reproducible with `python -m src.cost_analysis`.

## The dataset is old, narrow and anonymised

- **Age and coverage.** The ULB/Worldline data covers European
  cardholders over two days in September 2013 (284,807 transactions,
  492 fraud). That is 48 hours from one card portfolio, more than a
  decade ago. Fraud patterns, payment channels and attacker behaviour
  have moved on, so nothing here measures performance on present-day
  fraud.
- **Anonymised features.** `V1` to `V28` are PCA components of
  undisclosed original features. The model can only score
  transactions expressed in that exact space, the demo cannot accept
  a real bank transaction, and no feature has a real-world meaning to
  explain to a customer or an analyst. Permutation importance says
  where the signal sits (V14 dominates), not what it means.
- **One dataset, no external validation.** Every number comes from
  the same two days. The time holdout (train on the first 36 hours,
  test on the final 12) is the closest thing to a future test, and it
  is still inside the same 48 hours. There is no drift monitoring or
  retraining story, because two days of labelled data cannot support
  one.
- **Few fraud rows where it matters.** The test set holds 95 fraud
  and the time holdout 114, so intervals are wide (test PR-AUC 0.826,
  95% CI 0.748 to 0.898) and small differences between models or
  thresholds are not distinguishable from noise.

## Why this dataset anyway: the alternatives checked

No newer real, openly licensed card-fraud dataset was found. Real
recent fraud data is not published, for privacy and security reasons.
The realistic alternatives each trade one problem for another:

| Dataset | What it is | Why it was not used here |
|---|---|---|
| ULB/Worldline via OpenML 1597 (used) | 284,807 real European card transactions, two days in September 2013, 0.17% fraud, PCA features | Old and anonymised, but real, openly licensed (OpenML "Public", original listing ODbL/DbCL) and downloadable without an account, so anyone can reproduce this repo |
| IEEE-CIS Fraud Detection (Vesta, Kaggle 2019) | 590,540 real masked e-commerce transactions over about six months (Nov 2017 to May 2018), 3.5% fraud, 394 features | Newer and richer, but competition terms restrict use, access needs a Kaggle account and rules acceptance, raw data cannot be redistributed, and features are still largely anonymised. The strongest candidate for a future version |
| Sparkov (Kaggle, CC0) | 1,852,394 simulated transactions, Jan 2019 to Dec 2020, readable fields (merchant, category, amount, time), 0.52% fraud | Fully synthetic, so results would say nothing about real fraud, however clean the features look |
| IBM TabFormer / CardHistory-Fraud (Apache-2.0) | About 24.9M simulated transactions with card histories, 1991 to 2020 | Synthetic and very large; same realism problem as Sparkov, plus heavy compute for a small project |

Keeping ULB was a deliberate choice: a reproducible project on real
but old data, with the limits stated, over a synthetic dataset with
prettier features and meaningless metrics.

## The model and its scores

- **Model selection is not settled.** Histogram gradient boosting led
  random forest by 0.019 mean CV PR-AUC, less than the fold-to-fold
  noise (+/- 0.032 and +/- 0.036). Nested tuning of the winner over
  8 configurations found no real gain over its fixed configuration
  (outer-fold 0.853 against 0.852, paired difference +0.0007 with
  standard error 0.0029; see docs/strengthening.md), but a tuned
  random forest or logistic regression was not tried. The test set
  was used once, for the selected model only. Repeated CV under
  four split seeds gives means from 0.852 to 0.860, so the reported
  estimate is not a lucky seed.
- **Recall is 0.758 at the chosen threshold.** 23 of 95 test fraud
  (and 33 of 114 in the time holdout) score below the alert line.
  Forcing recall up collapses precision: the high-recall threshold
  catches 83 of 95 test fraud but raises 1,052 false alerts.
- **Raw scores are not calibrated probabilities.** Class-weighted
  training pushes them to the extremes: 99.83% of test rows score
  below 0.001 and 0.13% above 0.9. The demo therefore returns
  Platt-calibrated scores fitted on out-of-fold training data:
  cross-fitted log loss roughly halves (0.005194 to 0.002573),
  Brier improves slightly (0.000381 to 0.000379), ranking and alert
  decisions are unchanged, and the threshold maps from raw 0.873
  to calibrated 0.685. Middle scores still rest on small counts,
  so read a score as a better-scaled ranking with an alert line,
  not as an exact percentage.
- **The halfway demo preset alerts (0.759995 calibrated, 0.943433 raw).** It is a synthetic
  midpoint between the class medians, not a real transaction, and it
  alerts because the decision boundary sits much closer to the
  legitimate pattern than the midpoint in the features that matter.
  It shows the shape of the boundary, not a borderline real case.

## What a threshold costs: the missing business number

F1 picks the 0.873 threshold by balancing precision and recall, but
a real operator would compare the cost of a missed fraud with the
cost of reviewing a false alert. That ratio is not in the dataset.
`python -m src.cost_analysis` makes the trade-off explicit from the
measured counts, in false-alert units
(cost = false positives + ratio x false negatives):

Out-of-fold training counts (the legitimate basis for choosing):

| Threshold | Caught | False alerts | Missed | Cheapest when missed fraud costs |
|---|---|---|---|---|
| Best F1 (0.873) | 308 of 378 | 18 | 70 | under about 1.75x a false alert |
| Default 0.5 | 312 of 378 | 25 | 66 | about 1.75x to about 106x |
| High recall (3.8e-07) | 341 of 378 | 3,107 | 37 | over about 106x |

Two readings. The plain 0.5 threshold is cheaper than the best-F1
threshold as soon as a missed fraud costs more than 1.75 false
alerts, which is almost any realistic setting, and the difference is
small either way because the scores are bimodal. And the
high-recall point only pays if a missed fraud costs more than about
94 false alerts relative to best-F1 (about 106 relative to 0.5),
while multiplying alert volume by about 170. On the test set the
same arithmetic gives a break-even of about 95 against best-F1, and
about 191 on the time holdout, but those are descriptive checks, not
a licence to re-choose the threshold on test data.

This cost model is still simple: it ignores transaction amount,
review capacity and customer impact. It shows what extra information
a real deployment would need, rather than pretending F1 already
contains it.

## Engineering limits

- **Committed binary model.** The demo needs the fitted model in the
  repo (`demo/model.joblib`, about 1.1 MB, SHA-256 in
  `demo/model_card.json`). Joblib files are pickle-based and tied to
  the scikit-learn version, so both requirement files pin
  scikit-learn 1.10.0, the version the model was fitted with. Only
  load the model from this repository.
- **Free hosting sleeps.** The Render free tier spins down when idle,
  so the first demo request can take up to about a minute.
- **Tests and lint run in CI** (`.github/workflows/tests.yml`, free
  GitHub Actions) on every push: ruff over `src` and `tests`, then
  pytest using synthetic frames and the committed demo model; they
  need no dataset download.
