"""Columns of the UCI Chronic Kidney Disease dataset (400 patients, 24 features)."""

from __future__ import annotations

# Short name -> description, in the dataset's column order.
FEATURES: dict[str, str] = {
    "age": "Age (years)",
    "bp": "Blood pressure (mm/Hg)",
    "sg": "Urine specific gravity",
    "al": "Urine albumin (0-5)",
    "su": "Urine sugar (0-5)",
    "rbc": "Red blood cells in urine",
    "pc": "Pus cells in urine",
    "pcc": "Pus cell clumps",
    "ba": "Bacteria in urine",
    "bgr": "Blood glucose random (mg/dl)",
    "bu": "Blood urea (mg/dl)",
    "sc": "Serum creatinine (mg/dl)",
    "sod": "Sodium (mEq/L)",
    "pot": "Potassium (mEq/L)",
    "hemo": "Hemoglobin (g/dl)",
    "pcv": "Packed cell volume (%)",
    "wbcc": "White blood cell count (cells/cumm)",
    "rbcc": "Red blood cell count (millions/cmm)",
    "htn": "Hypertension",
    "dm": "Diabetes mellitus",
    "cad": "Coronary artery disease",
    "appet": "Appetite",
    "pe": "Pedal edema",
    "ane": "Anemia",
}

TARGET = "class"

# sg, al and su are recorded as discrete levels but are ordered, so they are
# treated as numbers rather than unrelated categories.
NUMERIC = ["age", "bp", "sg", "al", "su", "bgr", "bu", "sc", "sod", "pot", "hemo", "pcv", "wbcc", "rbcc"]

# Allowed values for each categorical column.
CATEGORICAL: dict[str, list[str]] = {
    "rbc": ["normal", "abnormal"],
    "pc": ["normal", "abnormal"],
    "pcc": ["notpresent", "present"],
    "ba": ["notpresent", "present"],
    "htn": ["no", "yes"],
    "dm": ["no", "yes"],
    "cad": ["no", "yes"],
    "appet": ["good", "poor"],
    "pe": ["no", "yes"],
    "ane": ["no", "yes"],
}

# The Kaggle copy of the dataset uses slightly different column names.
ALIASES = {"wc": "wbcc", "rc": "rbcc", "classification": "class"}

assert set(NUMERIC) | set(CATEGORICAL) == set(FEATURES)
