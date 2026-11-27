import numpy as np
import pandas as pd
import pytest

from ckd.data import clean, split_features_target
from ckd.models import BASELINE, METRICS, build_preprocessor, candidate_models, cross_validate_models, select_best
from tests.synthetic import make_raw_rows


@pytest.fixture(scope="module")
def data():
    return split_features_target(clean(make_raw_rows(n=200, seed=1)))


def test_preprocessor_handles_missing_values_and_categories(data):
    X, _ = data

    transformed = build_preprocessor().fit_transform(X)

    assert transformed.shape[0] == len(X)
    assert not np.isnan(transformed).any()


@pytest.mark.filterwarnings("ignore:Found unknown categories")
def test_preprocessor_ignores_unseen_categories(data):
    X, _ = data
    preprocessor = build_preprocessor().fit(X)
    unseen = X.head(1).copy()
    unseen["appet"] = "unknown"

    assert preprocessor.transform(unseen).shape[1] == preprocessor.transform(X.head(1)).shape[1]


def test_every_candidate_fits_and_predicts(data):
    X, y = data

    for name, pipeline in candidate_models().items():
        probabilities = pipeline.fit(X, y).predict_proba(X)[:, 1]
        assert probabilities.shape == (len(X),), name
        assert ((0 <= probabilities) & (probabilities <= 1)).all(), name


def test_cross_validation_reports_all_metrics_and_real_models_beat_baseline(data):
    X, y = data

    results = cross_validate_models(X, y, folds=3)

    assert set(METRICS) <= set(results.columns)
    assert results.loc[BASELINE, "roc_auc"] == pytest.approx(0.5)
    for name in results.index.drop(BASELINE):
        assert results.loc[name, "f1"] > results.loc[BASELINE, "f1"], name


def test_select_best_never_picks_the_baseline():
    results = pd.DataFrame(
        {"f1": [0.75, 0.90, 0.95, 0.95], "recall": [1.0, 0.92, 0.93, 0.97]},
        index=[BASELINE, "Logistic Regression", "Random Forest", "Gradient Boosting"],
    )

    assert select_best(results) == "Gradient Boosting"  # tie on F1 broken by recall
