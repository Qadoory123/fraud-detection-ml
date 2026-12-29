# Live demo: design and limits

The demo is a small FastAPI service (`src/web.py`) with a single-page
UI (`static/index.html`). It scores one transaction at a time with the
selected histogram gradient boosting model, passes the raw score
through Platt calibration fitted on out-of-fold training scores,
and compares it with the alert threshold fixed before test
evaluation (raw 0.873, calibrated 0.685; see
[docs/evaluation.md](evaluation.md) and
[docs/strengthening.md](strengthening.md)). Alert decisions are
identical to the evaluated raw-score rule. Nothing submitted is
stored.

## Routes

- `GET /` the demo page
- `GET /api/health` liveness plus whether the model loaded
- `GET /api/model` the model card and the example presets
- `POST /api/score` score one transaction (`Time`, `Amount`, `V1` to
  `V28`), validated with bounded ranges; anything else is rejected
  with 422

## Why a committed model file

Training artefacts normally stay out of git (`models/` is ignored).
The live demo needs the fitted model in the repo to run on free
hosting without retraining, so `python -m src.prepare_demo` copies
the selected model to `demo/model.joblib` (about 1.1 MB) and writes
`demo/model_card.json` next to it with the training rows, the fixed
threshold, the measured test results, the scikit-learn version and
the file's SHA-256. `.gitignore` keeps ignoring `*.joblib` everywhere
except that one file.

Joblib files are pickle-based, so only ever load the model from this
repository, and check it against the recorded SHA-256 if in doubt.
`requirements-demo.txt` pins scikit-learn to the version the model
was fitted with, because pickle model files are not guaranteed to
load across versions. The demo dependency set is deliberately slim:
no pandas, no matplotlib, no dataset download at runtime.

## Example presets

The three example patterns are class medians over the stratified
training set only (legitimate median, fraud median, and their
synthetic midpoint), written by `src/prepare_demo.py` to
`demo/presets.json` with their measured scores. No individual dataset
row is included, and the test set is never used, so the demo does
not redistribute the dataset or peek at evaluation data. Measured
preset scores: legitimate median 0.000468 (no alert), halfway mix
0.759995 (alert), fraud median 0.999814 (alert). The halfway mix
alerting is itself informative: the class-weighted model pushes
scores towards 0 and 1, so even a midpoint pattern lands far above
the threshold.

## Scoring path cannot drift from training

`src/scoring.py` rebuilds the 32 model features for a single row
without pandas, mirroring `src.preprocess.add_features`. A test
(`tests/test_web.py`) checks the two implementations agree exactly,
including zero amount and end-of-dataset time, so the demo cannot
quietly score a different feature space from the one evaluated.

## Limits, stated on the page too

- It scores patterns in this dataset's anonymised PCA feature space
  (`V1` to `V28`) only. There is no way to turn a real bank
  transaction into those components, so this is a demonstration of
  the trained model, not a usable fraud checker.
- Trained on two days of European card transactions from September
  2013; it says nothing about present-day fraud.
- The returned score is Platt-calibrated on out-of-fold training
  scores (raw scores pile up near 0 and 1 from class-weighted
  training), and about a quarter of test fraud scored below the
  alert threshold (recall 0.758 at raw 0.873).
- The free hosting tier sleeps when idle, so the first request can
  take up to about a minute.

## Run it locally

```bash
pip install -r requirements-demo.txt
uvicorn src.web:app --reload
```

Then open http://127.0.0.1:8000. To regenerate the demo assets after
retraining: `python -m src.models`, `python -m src.evaluate`, then
`python -m src.prepare_demo`.
