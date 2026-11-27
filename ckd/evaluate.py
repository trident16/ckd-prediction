"""Test-set metrics and charts."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files, never open windows

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from ckd.schema import FEATURES, TARGET

LABELS = ["Not CKD", "CKD"]


def compute_metrics(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict:
    predictions = pipeline.predict(X)
    probabilities = pipeline.predict_proba(X)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
    }


def feature_importance(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series,
                       seed: int = 42, repeats: int = 30) -> pd.DataFrame:
    """Permutation importance: how much ROC-AUC drops when one feature is shuffled.

    It's measured on the original 24 features (not the encoded columns), so
    the result reads directly as "hemoglobin matters most", for example.
    """
    result = permutation_importance(pipeline, X, y, scoring="roc_auc", n_repeats=repeats,
                                    random_state=seed, n_jobs=-1)
    return (pd.DataFrame({"feature": X.columns, "importance": result.importances_mean,
                          "std": result.importances_std})
            .assign(description=lambda d: d["feature"].map(FEATURES))
            .sort_values("importance", ascending=False)
            .reset_index(drop=True))


def plot_dataset_overview(df: pd.DataFrame, path: Path) -> None:
    missing = (df[list(FEATURES)].isna().mean() * 100).sort_values(ascending=False)
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1, 3]})

    counts = df[TARGET].map({1: "CKD", 0: "Not CKD"}).value_counts().reindex(["CKD", "Not CKD"])
    left.bar(counts.index, counts.values, color=["#c0392b", "#2e86c1"])
    left.set_title("Patients by class")
    for i, value in enumerate(counts.values):
        left.text(i, value, str(value), ha="center", va="bottom")

    right.bar(missing.index, missing.values, color="#7f8c8d")
    right.set_title("Missing values by feature (%)")
    right.tick_params(axis="x", rotation=60)

    _save(fig, path)


def plot_confusion_matrix(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(pipeline, X, y, display_labels=LABELS, cmap="Blues",
                                          colorbar=False, ax=ax)
    ax.set_title(title)
    _save(fig, path)


def plot_roc_curves(pipelines: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    for name, pipeline in pipelines.items():
        RocCurveDisplay.from_estimator(pipeline, X, y, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
    ax.set_title("ROC curves on the test set")
    _save(fig, path)


def plot_feature_importance(importance: pd.DataFrame, path: Path, top: int = 12) -> None:
    data = importance.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(data["description"], data["importance"], xerr=data["std"], color="#16a085")
    ax.set_xlabel("Drop in ROC-AUC when the feature is shuffled")
    ax.set_title(f"Top {top} features (permutation importance)")
    _save(fig, path)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def format_table(frame: pd.DataFrame, columns: list[str]) -> str:
    """Markdown table with values to 3 decimals."""
    names = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall", "f1": "F1",
             "roc_auc": "ROC-AUC"}
    header = "| Model | " + " | ".join(names.get(c, c) for c in columns) + " |"
    divider = "|---|" + "---:|" * len(columns)
    rows = [f"| {name} | " + " | ".join(f"{frame.loc[name, c]:.3f}" for c in columns) + " |"
            for name in frame.index]
    return "\n".join([header, divider, *rows])

