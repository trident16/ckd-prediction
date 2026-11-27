"""Estimate CKD probability for one patient with the trained model.

    python -m ckd.predict examples/patient.json

For learning and demonstration only. Not a medical device and not for
diagnosing anyone.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ckd.schema import CATEGORICAL, FEATURES, NUMERIC

DEFAULT_MODEL = Path("models/ckd_model.joblib")


class InputError(ValueError):
    """The patient record can't be used."""


@dataclass
class Prediction:
    probability: float
    label: str
    missing_features: list[str]
    model_name: str

    def as_dict(self) -> dict:
        return {"ckd_probability": round(self.probability, 4), "prediction": self.label,
                "missing_features": self.missing_features, "model": self.model_name}


def patient_frame(patient: dict) -> pd.DataFrame:
    """Turn a {feature: value} record into a one-row DataFrame the model accepts.

    Features left out are treated as missing and filled in by the model's
    imputer, the same way missing values were handled in training.
    """
    unknown = sorted(set(patient) - set(FEATURES))
    if unknown:
        raise InputError(f"Unknown fields: {', '.join(unknown)}. Valid fields: {', '.join(FEATURES)}")

    row = {}
    for feature in NUMERIC:
        value = patient.get(feature)
        try:
            row[feature] = np.nan if value is None else float(value)
        except (TypeError, ValueError):
            raise InputError(f"'{feature}' must be a number, got {value!r}") from None
    for feature, allowed in CATEGORICAL.items():
        value = patient.get(feature)
        if value is None:
            row[feature] = np.nan
            continue
        value = str(value).strip().lower()
        if value not in allowed:
            raise InputError(f"'{feature}' must be one of {allowed}, got {value!r}")
        row[feature] = value
    return pd.DataFrame([row])[list(FEATURES)]


def predict(patient: dict, model_path: Path = DEFAULT_MODEL, threshold: float = 0.5) -> Prediction:
    if not model_path.exists():
        raise FileNotFoundError(f"No model at {model_path}. Train one first: python -m ckd.train")
    bundle = joblib.load(model_path)
    frame = patient_frame(patient)
    probability = float(bundle["pipeline"].predict_proba(frame)[0, 1])
    return Prediction(
        probability=probability,
        label="CKD" if probability >= threshold else "Not CKD",
        missing_features=[f for f in FEATURES if f not in patient or patient[f] is None],
        model_name=bundle["model_name"],
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Estimate CKD probability for a patient record (JSON).")
    parser.add_argument("patient", type=Path, help="JSON file with feature values, e.g. examples/patient.json")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args(argv)

    result = predict(json.loads(args.patient.read_text()), args.model, args.threshold)
    print(json.dumps(result.as_dict(), indent=2))
    print("Note: for demonstration only, not medical advice.")


if __name__ == "__main__":
    main()
