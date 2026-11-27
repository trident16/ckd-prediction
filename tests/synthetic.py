"""Synthetic patients with the same columns as the real dataset.

Tests use these so they run without downloading anything. The values are
random but follow the same broad pattern as the real data (CKD patients
have lower hemoglobin and higher serum creatinine), so models can learn.
They are NOT real patient data and are never used for reported results.
"""

import numpy as np
import pandas as pd

from ckd.schema import CATEGORICAL, FEATURES, NUMERIC, TARGET


def make_raw_rows(n: int = 200, seed: int = 0, missing_rate: float = 0.08) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ckd = rng.random(n) < 0.6
    data = {}
    for column in NUMERIC:
        data[column] = rng.normal(50, 10, n)
    data["hemo"] = np.where(ckd, rng.normal(10, 2, n), rng.normal(15, 1.5, n))
    data["sc"] = np.where(ckd, rng.normal(4, 2, n).clip(0.5), rng.normal(0.9, 0.2, n).clip(0.4))
    data["sg"] = np.where(ckd, rng.choice([1.005, 1.010, 1.015], n), rng.choice([1.020, 1.025], n))

    for column, (normal, abnormal) in CATEGORICAL.items():
        p_abnormal = np.where(ckd, 0.5, 0.05)
        data[column] = np.where(rng.random(n) < p_abnormal, abnormal, normal)

    df = pd.DataFrame(data)[list(FEATURES)].round(3).astype(str)
    df[TARGET] = np.where(ckd, "ckd", "notckd")

    mask = rng.random(df[list(FEATURES)].shape) < missing_rate
    features = df[list(FEATURES)].mask(mask, "?")
    return pd.concat([features, df[TARGET]], axis=1)


def make_arff(n: int = 30, seed: int = 0) -> str:
    rows = make_raw_rows(n, seed)
    header = "@relation Chronic_Kidney_Disease\n" + "".join(
        f"@attribute '{c}' string\n" for c in rows.columns
    )
    lines = [",".join(values) for values in rows.astype(str).values.tolist()]
    # Reproduce the real file's quirks.
    lines[0] = lines[0].replace(",no,", ",\tno,", 1)
    lines[1] = lines[1].replace(",yes,", ", yes,", 1)
    lines[2] = lines[2].replace(",", ",,", 1)
    lines[3] = lines[3] + "\t"
    return header + "\n@data\n" + "\n".join(lines) + "\n"
