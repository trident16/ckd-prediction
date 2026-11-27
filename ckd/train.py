"""Train, compare and evaluate models, then save the best one.

    python -m ckd.train --data data/raw/chronic+kidney+disease.zip
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.model_selection import train_test_split

from ckd import __version__
from ckd.data import load_dataset, split_features_target, summarise
from ckd.evaluate import (
    compute_metrics,
    feature_importance,
    format_table,
    plot_confusion_matrix,
    plot_dataset_overview,
    plot_feature_importance,
    plot_roc_curves,
)
from ckd.models import BASELINE, METRICS, candidate_models, cross_validate_models, select_best
from ckd.schema import FEATURES

DATA_DIR = Path("data/raw")


def find_data_file(directory: Path = DATA_DIR) -> Path:
    for pattern in ("*.zip", "*full*.arff", "*.arff", "*.csv"):
        matches = sorted(directory.glob(pattern))
        if matches:
            return matches[0]
    raise FileNotFoundError(
        f"No dataset found in {directory}/. Download it from "
        "https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease and put the zip there."
    )


def run(data_path: Path, reports_dir: Path, model_path: Path, test_size: float = 0.2,
        seed: int = 42, folds: int = 5) -> dict:
    df = load_dataset(data_path)
    X, y = split_features_target(df)

    # Hold out a test set first; everything else (CV, model choice) only sees the training part.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed)

    cv_results = cross_validate_models(X_train, y_train, folds=folds, seed=seed)
    best_name = select_best(cv_results)

    fitted = {name: pipeline.fit(X_train, y_train) for name, pipeline in candidate_models(seed).items()}
    best = fitted[best_name]

    test_results = {name: compute_metrics(pipeline, X_test, y_test) for name, pipeline in fitted.items()}
    importance = feature_importance(best, X_test, y_test, seed=seed)

    figures = reports_dir / "figures"
    plot_dataset_overview(df, figures / "dataset_overview.png")
    plot_confusion_matrix(best, X_test, y_test, f"{best_name}: test set", figures / "confusion_matrix.png")
    plot_roc_curves({n: p for n, p in fitted.items() if n != BASELINE}, X_test, y_test, figures / "roc_curves.png")
    plot_feature_importance(importance, figures / "feature_importance.png")

    report = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "data_file": data_path.name,
        "dataset": summarise(df),
        "split": {"train": int(len(X_train)), "test": int(len(X_test)), "seed": seed, "cv_folds": folds},
        "best_model": best_name,
        "cross_validation": cv_results.round(4).reset_index().to_dict(orient="records"),
        "test": test_results,
        "feature_importance": importance.round(4).to_dict(orient="records"),
        "versions": {"ckd": __version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__},
    }

    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    (reports_dir / "results.md").write_text(_markdown_report(report, cv_results))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": best, "model_name": best_name, "features": list(FEATURES),
                 "trained_at": report["trained_at"], "versions": report["versions"]}, model_path)
    return report


def _markdown_report(report: dict, cv_results: pd.DataFrame) -> str:
    test = pd.DataFrame({name: {m: values[m] for m in METRICS} for name, values in report["test"].items()}).T
    matrix = report["test"][report["best_model"]]["confusion_matrix"]
    top = report["feature_importance"][:5]
    data = report["dataset"]
    return "\n".join([
        "# Results",
        "",
        f"Dataset: {data['patients']} patients ({data['ckd']} CKD, {data['not_ckd']} not CKD). "
        f"Train/test split {report['split']['train']}/{report['split']['test']}, stratified, seed {report['split']['seed']}.",
        "",
        f"## Cross-validation on the training set ({report['split']['cv_folds']}-fold, mean)",
        "",
        format_table(cv_results, METRICS),
        "",
        "## Held-out test set",
        "",
        format_table(test, METRICS),
        "",
        f"**Selected model:** {report['best_model']} (best cross-validated F1).",
        "",
        f"Confusion matrix: {matrix['true_positive']} CKD correctly flagged, "
        f"{matrix['false_negative']} CKD missed, {matrix['false_positive']} false alarms, "
        f"{matrix['true_negative']} healthy correctly cleared.",
        "",
        "## Most important features",
        "",
        *[f"{i}. {row['description']} (`{row['feature']}`): {row['importance']:.3f}" for i, row in enumerate(top, 1)],
        "",
    ])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate CKD prediction models.")
    parser.add_argument("--data", type=Path, help="Dataset file (.zip, .arff or .csv). Default: first one in data/raw/")
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    parser.add_argument("--model", type=Path, default=Path("models/ckd_model.joblib"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args(argv)

    data_path = args.data or find_data_file()
    report = run(data_path, args.reports, args.model, args.test_size, args.seed, args.folds)

    best = report["test"][report["best_model"]]
    print(f"Best model: {report['best_model']}")
    print("Test set: " + ", ".join(f"{m} {best[m]:.3f}" for m in METRICS))
    print(f"Reports written to {args.reports}/, model saved to {args.model}")


if __name__ == "__main__":
    main()
