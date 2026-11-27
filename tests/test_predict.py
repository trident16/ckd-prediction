import json

import numpy as np
import pytest

from ckd.predict import InputError, main, patient_frame, predict
from ckd.schema import FEATURES
from ckd.train import run
from tests.synthetic import make_arff

HEALTHY = {"age": 40, "bp": 70, "sg": 1.025, "al": 0, "su": 0, "hemo": 15.5, "sc": 0.8,
           "htn": "no", "dm": "no", "appet": "good", "pe": "no", "ane": "no"}
CKD = {"age": 60, "bp": 90, "sg": 1.010, "al": 3, "su": 1, "hemo": 8.5, "sc": 6.0,
       "htn": "yes", "dm": "yes", "appet": "poor", "pe": "yes", "ane": "yes"}


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    root = tmp_path_factory.mktemp("model")
    data = root / "ckd.arff"
    data.write_text(make_arff(n=200, seed=5))
    run(data, root / "reports", root / "model.joblib", folds=3)
    return root / "model.joblib"


def test_partial_record_fills_missing_features_with_nan():
    frame = patient_frame({"hemo": 12, "htn": "YES "})

    assert list(frame.columns) == list(FEATURES)
    assert frame.loc[0, "hemo"] == 12.0
    assert frame.loc[0, "htn"] == "yes"
    assert np.isnan(frame.loc[0, "sc"])


@pytest.mark.parametrize("record, message", [
    ({"heigth": 180}, "Unknown fields: heigth"),
    ({"hemo": "low"}, "'hemo' must be a number"),
    ({"htn": "maybe"}, "'htn' must be one of"),
])
def test_invalid_records_are_rejected(record, message):
    with pytest.raises(InputError, match=message):
        patient_frame(record)


def test_clear_cases_are_classified_correctly(model_path):
    healthy = predict(HEALTHY, model_path)
    ckd = predict(CKD, model_path)

    assert healthy.label == "Not CKD"
    assert ckd.label == "CKD"
    assert ckd.probability > healthy.probability
    assert "rbc" in healthy.missing_features


def test_missing_model_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m ckd.train"):
        predict(HEALTHY, tmp_path / "nope.joblib")


def test_command_line_prints_json(model_path, tmp_path, capsys):
    patient = tmp_path / "patient.json"
    patient.write_text(json.dumps(CKD))

    main([str(patient), "--model", str(model_path)])

    output = capsys.readouterr().out
    result = json.loads(output[: output.rindex("}") + 1])
    assert result["prediction"] == "CKD"
    assert 0 <= result["ckd_probability"] <= 1
