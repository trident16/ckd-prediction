# Results

Dataset: 400 patients (250 CKD, 150 not CKD). Train/test split 320/80, stratified, seed 42.

## Cross-validation on the training set (5-fold, mean)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (always predicts CKD) | 0.625 | 0.625 | 1.000 | 0.769 | 0.500 |
| Logistic Regression | 0.981 | 0.990 | 0.980 | 0.985 | 0.999 |
| Random Forest | 0.991 | 0.986 | 1.000 | 0.993 | 0.999 |
| Gradient Boosting | 0.997 | 1.000 | 0.995 | 0.997 | 1.000 |

## Held-out test set

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Baseline (always predicts CKD) | 0.625 | 0.625 | 1.000 | 0.769 | 0.500 |
| Logistic Regression | 0.975 | 1.000 | 0.960 | 0.980 | 0.999 |
| Random Forest | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Gradient Boosting | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

**Selected model:** Gradient Boosting (best cross-validated F1).

Confusion matrix: 50 CKD correctly flagged, 0 CKD missed, 0 false alarms, 30 healthy correctly cleared.

## Most important features

1. Urine specific gravity (`sg`): 0.025
2. Hemoglobin (g/dl) (`hemo`): 0.013
3. Serum creatinine (mg/dl) (`sc`): 0.008
4. Urine albumin (0-5) (`al`): 0.006
5. Urine sugar (0-5) (`su`): 0.000
