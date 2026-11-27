"""How much do the results depend on the particular train/test split?

With only 400 patients, one 80-patient test set can make a model look
perfect or flawed by luck. This repeats the whole procedure (split, choose
a model by cross-validation, evaluate on the held-out part) with different
random seeds and reports the spread.

    python -m ckd.stability --runs 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ckd.data import load_dataset, split_features_target
from ckd.evaluate import compute_metrics
from ckd.models import METRICS, candidate_models, cross_validate_models, select_best
from ckd.train import find_data_file


def repeated_evaluation(df: pd.DataFrame, seeds: list[int], test_size: float = 0.2,
                        folds: int = 5) -> pd.DataFrame:
    X, y = split_features_target(df)
    rows = []
    for seed in seeds:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=y, random_state=seed)
        best_name = select_best(cross_validate_models(X_train, y_train, folds=folds, seed=seed))
        model = candidate_models(seed)[best_name].fit(X_train, y_train)
        metrics = compute_metrics(model, X_test, y_test)
        matrix = metrics.pop("confusion_matrix")
        rows.append({"seed": seed, "model": best_name, **metrics,
                     "missed_ckd": matrix["false_negative"], "false_alarms": matrix["false_positive"]})
    return pd.DataFrame(rows)


def summary_markdown(runs: pd.DataFrame, test_size: int) -> str:
    lines = [
        "# Stability across random splits",
        "",
        f"The full procedure was repeated with {len(runs)} different random seeds "
        f"({test_size} test patients each time).",
        "",
        "| Metric | Mean | Min | Max |",
        "|---|---:|---:|---:|",
        *[f"| {m.replace('_', '-').upper() if m == 'roc_auc' else m.title()} | "
          f"{runs[m].mean():.3f} | {runs[m].min():.3f} | {runs[m].max():.3f} |" for m in METRICS],
        "",
        f"Across all {len(runs) * test_size} test predictions: "
        f"{_count(int(runs['missed_ckd'].sum()), 'CKD case')} missed, "
        f"{_count(int(runs['false_alarms'].sum()), 'false alarm')}.",
        "",
        "Model chosen by cross-validation: "
        + ", ".join(f"{name} ({count}x)" for name, count in runs["model"].value_counts().items()) + ".",
        "",
    ]
    return "\n".join(lines)


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Repeat training/evaluation over several random splits.")
    parser.add_argument("--data", type=Path)
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--reports", type=Path, default=Path("reports"))
    args = parser.parse_args(argv)

    df = load_dataset(args.data or find_data_file())
    runs = repeated_evaluation(df, seeds=list(range(1, args.runs + 1)))
    test_size = round(len(df) * 0.2)

    args.reports.mkdir(parents=True, exist_ok=True)
    (args.reports / "stability.md").write_text(summary_markdown(runs, test_size))
    (args.reports / "stability.json").write_text(json.dumps(runs.round(4).to_dict(orient="records"), indent=2))
    print(summary_markdown(runs, test_size))


if __name__ == "__main__":
    main()
