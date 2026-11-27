import json

import joblib
import pytest

from ckd.models import BASELINE
from ckd.schema import FEATURES
from ckd.train import find_data_file, main
from tests.synthetic import make_arff


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    data = root / "data" / "raw"
    data.mkdir(parents=True)
    (data / "chronic_kidney_disease_full.arff").write_text(make_arff(n=200, seed=3))

    main(["--data", str(data / "chronic_kidney_disease_full.arff"),
          "--reports", str(root / "reports"), "--model", str(root / "models" / "model.joblib"),
          "--folds", "3"])
    return root


def test_reports_and_figures_are_written(trained):
    reports = trained / "reports"
    for name in ("metrics.json", "results.md", "figures/dataset_overview.png",
                 "figures/confusion_matrix.png", "figures/roc_curves.png", "figures/feature_importance.png"):
        assert (reports / name).stat().st_size > 0, name


def test_metrics_report_is_complete(trained):
    report = json.loads((trained / "reports" / "metrics.json").read_text())

    assert report["dataset"]["patients"] == 200
    assert report["split"] == {"train": 160, "test": 40, "seed": 42, "cv_folds": 3}
    assert report["best_model"] != BASELINE
    assert set(report["test"]) == {r["model"] for r in report["cross_validation"]}
    matrix = report["test"][report["best_model"]]["confusion_matrix"]
    assert sum(matrix.values()) == 40
    assert len(report["feature_importance"]) == len(FEATURES)


def test_results_markdown_mentions_selected_model(trained):
    text = (trained / "reports" / "results.md").read_text()
    report = json.loads((trained / "reports" / "metrics.json").read_text())

    assert f"**Selected model:** {report['best_model']}" in text
    assert "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |" in text


def test_saved_model_can_predict(trained):
    bundle = joblib.load(trained / "models" / "model.joblib")

    assert bundle["features"] == list(FEATURES)
    assert hasattr(bundle["pipeline"], "predict_proba")


def test_missing_dataset_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="archive.ics.uci.edu"):
        find_data_file(tmp_path)
