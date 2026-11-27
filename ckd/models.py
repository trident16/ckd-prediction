"""Preprocessing and candidate models, compared with cross-validation."""

from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ckd.schema import CATEGORICAL, NUMERIC

BASELINE = "Baseline (always predicts CKD)"
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def build_preprocessor() -> ColumnTransformer:
    """Fill in missing values, then scale numbers and one-hot encode categories.

    The imputers learn their fill values (medians, most common category) from
    the training data only, because they run inside the pipeline. Filling
    them in beforehand on the whole dataset would leak test information.
    """
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", categorical, list(CATEGORICAL)),
    ])


def candidate_models(seed: int = 42) -> dict[str, Pipeline]:
    """A baseline plus three models of increasing flexibility."""
    estimators = {
        BASELINE: DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=seed, n_jobs=-1),
        "Gradient Boosting": HistGradientBoostingClassifier(random_state=seed),
    }
    return {name: Pipeline([("preprocess", build_preprocessor()), ("model", estimator)])
            for name, estimator in estimators.items()}


def cross_validate_models(X: pd.DataFrame, y: pd.Series, folds: int = 5, seed: int = 42) -> pd.DataFrame:
    """Mean and standard deviation of each metric over stratified k-fold CV.

    Stratified folds keep the CKD / not-CKD ratio the same in every fold,
    which matters with only a few hundred patients.
    """
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows = []
    for name, pipeline in candidate_models(seed).items():
        scores = cross_validate(pipeline, X, y, cv=splitter, scoring=METRICS)
        row = {"model": name}
        for metric in METRICS:
            values = scores[f"test_{metric}"]
            row[metric] = float(values.mean())
            row[f"{metric}_std"] = float(values.std())
        rows.append(row)
    return pd.DataFrame(rows).set_index("model")


def select_best(results: pd.DataFrame) -> str:
    """Pick the model with the best F1, breaking ties by recall.

    Recall alone would be misleading: the baseline that labels everyone as
    CKD has perfect recall and is useless. F1 rewards catching CKD cases
    (recall) without flagging every healthy patient (precision).
    """
    candidates = results.drop(index=BASELINE, errors="ignore")
    ranked = candidates.sort_values(["f1", "recall"], ascending=False)
    return str(ranked.index[0])
