# Stability across random splits

The full procedure was repeated with 10 different random seeds (80 test patients each time).

| Metric | Mean | Min | Max |
|---|---:|---:|---:|
| Accuracy | 0.994 | 0.975 | 1.000 |
| Precision | 0.992 | 0.962 | 1.000 |
| Recall | 0.998 | 0.980 | 1.000 |
| F1 | 0.995 | 0.980 | 1.000 |
| ROC-AUC | 1.000 | 0.999 | 1.000 |

Across all 800 test predictions: 1 CKD case missed, 4 false alarms.

Model chosen by cross-validation: Random Forest (7x), Gradient Boosting (3x).
