# Dataset source

## Credit Card Fraud Detection (ULB / Worldline)

- **What:** 284,807 credit card transactions made by European cardholders
  over two days in September 2013. 492 are labelled fraud (0.172%).
- **Creators:** Machine Learning Group of the Universite Libre de Bruxelles
  (ULB), in a research collaboration with Worldline. Dataset authors on
  OpenML: Andrea Dal Pozzolo, Olivier Caelen and Gianluca Bontempi.
- **Download used by this project:** OpenML dataset `creditcard`,
  data id 1597, https://www.openml.org/d/1597
  The code in `src/data.py` queries the OpenML API for the current parquet
  file URL, downloads it into `data/raw/` (gitignored) and refuses to
  use it unless the shape and class counts match the published
  description (284,807 rows, 492 fraud).
- **Original listing:** Kaggle, `mlg-ulb/creditcardfraud`,
  https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud
- **Licence:** OpenML lists the licence of dataset 1597 as "Public".
  The original Kaggle listing gives the database under the Open Data
  Commons Open Database License (ODbL) and its contents under the
  Database Contents License (DbCL) 1.0. Either way the data may be used
  and shared with attribution. This repository does not redistribute
  the raw data; it downloads it from OpenML at run time.
- **Please cite:** Andrea Dal Pozzolo, Olivier Caelen, Reid A. Johnson
  and Gianluca Bontempi. "Calibrating Probability with Undersampling
  for Unbalanced Classification." Symposium on Computational
  Intelligence and Data Mining (CIDM), IEEE, 2015.

## Columns

| Column | Meaning |
|---|---|
| `Time` | Seconds between this transaction and the first one in the dataset |
| `V1` to `V28` | Principal components from a PCA of the original, undisclosed features |
| `Amount` | Transaction amount (currency not stated by the source) |
| `Class` | Target: 1 = fraud, 0 = legitimate |

## Known limitations

- `V1` to `V28` are anonymised PCA components, so a model trained here
  can only score transactions expressed in this exact feature space. It
  cannot be pointed at raw transactions from another bank.
- The data covers two days in 2013. Fraud patterns drift, so results
  here say nothing about performance on present-day traffic.
- The extreme class imbalance (about 1 fraud per 578 legitimate
  transactions) makes accuracy meaningless and shapes every modelling
  choice in this project. See `docs/research.md`.
