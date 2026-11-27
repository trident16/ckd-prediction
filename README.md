# Chronic Kidney Disease Prediction

[![CI](https://github.com/trident16/ckd-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/trident16/ckd-prediction/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange)

Predicting chronic kidney disease (CKD) from routine blood and urine tests, using the [UCI Chronic Kidney Disease dataset](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) (400 patients, 24 clinical features).

The project covers the full workflow: cleaning a messy real-world file, comparing models with leakage-free cross-validation, evaluating on held-out data, explaining which measurements drive predictions, and checking how stable the results are.

> **For learning and demonstration only.** This is not a medical device and must not be used to diagnose anyone.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (always predicts CKD) | 0.625 | 0.625 | 1.000 | 0.769 | 0.500 |
| Logistic Regression | 0.975 | 1.000 | 0.960 | 0.980 | 0.999 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| **Gradient Boosting** (selected) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

*Held-out test set of 80 patients (seed 42). Gradient Boosting was selected by cross-validated F1 on the training set, before the test set was used.*

**Don't read this as "100% accurate."** Eighty patients is a small test set, so I repeated the whole procedure (split, model selection, evaluation) over **10 random splits**:

| Metric | Mean | Min | Max |
|---|---:|---:|---:|
| Accuracy | 0.994 | 0.975 | 1.000 |
| Recall | 0.998 | 0.980 | 1.000 |
| F1 | 0.995 | 0.980 | 1.000 |

Across 800 test predictions the selected model **missed 1 CKD case and raised 4 false alarms.** Full numbers are in [`reports/results.md`](reports/results.md) and [`reports/stability.md`](reports/stability.md).

### Why the scores are so high

This dataset is known to be nearly separable. Patients with CKD have clearly abnormal values on a few standard kidney markers, and permutation importance shows the model relies almost entirely on four of them:

![Feature importance](reports/figures/feature_importance.png)

1. **Urine specific gravity:** CKD reduces the kidney's ability to concentrate urine
2. **Hemoglobin:** CKD often causes anemia
3. **Serum creatinine:** a direct measure of kidney filtration
4. **Urine albumin:** protein leaking into urine indicates kidney damage

These are the markers clinicians use, which is a good sign the model learned something real rather than an artifact. The same results on a larger, more varied hospital population would be lower, and this dataset alone can't show how much lower.

## What's in the pipeline

**1. Cleaning a messy file.** The UCI file is an ARFF file that standard readers can't parse: values with stray tabs (`\tyes`), `?` for missing values, and rows with an extra empty field. `ckd/data.py` parses it by hand, validates every categorical value, and converts the label to 1 (CKD) / 0 (not CKD). A check against the raw file confirms no real values are dropped.

![Dataset overview](reports/figures/dataset_overview.png)

**2. Handling missing data without leakage.** Up to 38% of a column is missing. Imputation (median for numbers, most common value for categories, plus "was missing" indicator columns) runs **inside** a scikit-learn `Pipeline`, so in every cross-validation fold the fill values are learned from training data only.

**3. Comparing models fairly.**
- 80/20 stratified split. The test set is put aside before anything else.
- 5-fold stratified cross-validation on the training set for a baseline, Logistic Regression, Random Forest and Gradient Boosting.
- The model with the best cross-validated **F1** is selected. Recall alone would be misleading: the baseline that labels everyone as CKD has perfect recall and is useless.

**4. Evaluating and explaining.** Test-set metrics, confusion matrix, ROC curves and permutation importance on the original 24 features.

![ROC curves](reports/figures/roc_curves.png) ![Confusion matrix](reports/figures/confusion_matrix.png)

**5. Checking stability.** `python -m ckd.stability` repeats steps 1–4 over many random seeds, because one small test set can make any model look perfect or flawed by luck.

## Getting started

```bash
git clone https://github.com/trident16/ckd-prediction.git
cd ckd-prediction
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m ckd.train          # trains, writes reports/ and models/ckd_model.joblib
python -m ckd.stability      # repeats the evaluation over 10 random splits
```

The dataset is included in `data/raw/`. To predict for one patient with the trained model:

```bash
python -m ckd.predict examples/patient.json
```
```json
{
  "ckd_probability": 1.0,
  "prediction": "CKD",
  "missing_features": ["wbcc", "rbcc"],
  "model": "Gradient Boosting"
}
```

`examples/patient.json` is a made-up record. Fields you leave out are treated as missing and filled in the same way as during training.

## Running the tests

```bash
pip install -r requirements-dev.txt
pytest
```

The 28 tests use **synthetic patients** (`tests/synthetic.py`) that mimic the real file's columns and formatting quirks, so they run quickly without the dataset. They cover parsing and cleaning, preprocessing, model comparison, the training run and its reports, prediction input validation, and the stability check.

## Project structure

```
ckd/
├── schema.py      The 24 features, their types and allowed values
├── data.py        Load and clean the ARFF / CSV file
├── models.py      Preprocessing pipeline, candidate models, cross-validation
├── evaluate.py    Test metrics, permutation importance, charts
├── train.py       End-to-end training run (python -m ckd.train)
├── stability.py   Repeat the evaluation over many splits
└── predict.py     Predict for one patient (python -m ckd.predict)
data/raw/          UCI dataset (chronic_kidney_disease_full.arff)
reports/           Results, metrics and figures from the last run
tests/             pytest tests with synthetic data
```

## Limitations and next steps

- **Small, single-source dataset:** 400 patients from one hospital (Apollo Hospitals, Karaikudi, India) collected over about two months. External validation on another population is the real test.
- **Probability calibration:** the scores separate the classes well, but a calibrated probability (e.g. via `CalibratedClassifierCV`) would matter if the number were shown to a clinician.
- **Fewer inputs:** since four markers carry almost all the signal, a model built only on them would be simpler to use and is worth comparing.
- **Threshold choice:** the 0.5 threshold could be tuned to favour recall for a screening use case.

## Dataset

Rubini, L., Soundarapandian, P., and Eswaran, P. (2015). *Chronic Kidney Disease* [Dataset]. UCI Machine Learning Repository. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The copy in `data/raw/` is the unmodified `chronic_kidney_disease_full.arff` from the UCI download.

## Author

**Tarun Reddy Nalla**: [LinkedIn](https://www.linkedin.com/in/tarunreddynalla/) · [GitHub](https://github.com/trident16)
