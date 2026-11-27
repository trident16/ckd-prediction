"""Load and clean the Chronic Kidney Disease dataset.

The original UCI file is an ARFF file with known formatting problems: stray
tabs and spaces inside values ("\\tyes", " yes"), "?" for missing values, and
a few rows with an extra empty field. Standard ARFF readers fail on it, so it
is parsed by hand here. The CSV copy from Kaggle is also accepted.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from ckd.schema import ALIASES, CATEGORICAL, FEATURES, NUMERIC, TARGET

COLUMNS = [*FEATURES, TARGET]


class DataError(ValueError):
    """The file isn't a usable CKD dataset."""


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load the dataset from a .arff, .csv or the UCI .zip download and clean it.

    Returns one row per patient: numeric columns as floats, categorical
    columns as lower-case strings, missing values as NaN, and ``class``
    as 1 (CKD) or 0 (not CKD).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".zip":
        raw = _read_zip(path)
    elif suffix == ".arff":
        raw = parse_arff(path.read_text(encoding="utf-8", errors="replace"))
    elif suffix == ".csv":
        raw = pd.read_csv(path, dtype=str)
    else:
        raise DataError(f"Unsupported file type: {path.name} (use .zip, .arff or .csv)")
    return clean(raw)


def parse_arff(text: str) -> pd.DataFrame:
    """Parse the @data section of the CKD ARFF file into raw strings."""
    lines = text.splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data") + 1
    except StopIteration:
        raise DataError("No @data section found in ARFF file") from None

    rows = []
    for line in lines[start:]:
        line = line.strip()
        if not line or line.startswith("%"):
            continue
        values = [v.strip() for v in line.split(",")]
        # Some rows contain an extra empty field ("...,,..."); drop empties
        # until the row has the right number of columns.
        while len(values) > len(COLUMNS) and "" in values:
            values.remove("")
        if len(values) != len(COLUMNS):
            raise DataError(f"Expected {len(COLUMNS)} values, got {len(values)}: {line[:80]}")
        rows.append(values)

    if not rows:
        raise DataError("ARFF file has no data rows")
    return pd.DataFrame(rows, columns=COLUMNS)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names and values; see :func:`load_dataset`."""
    df = raw.rename(columns=lambda c: ALIASES.get(str(c).strip().lower(), str(c).strip().lower()))
    df = df.drop(columns=[c for c in ("id",) if c in df.columns])

    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Missing columns: {', '.join(missing)}")
    df = df[COLUMNS].copy()

    # Strip whitespace/tabs and turn "?" or "" into proper missing values.
    for column in COLUMNS:
        df[column] = (
            df[column].astype("string").str.strip().str.lower()
            .replace({"?": pd.NA, "": pd.NA, "nan": pd.NA})
        )

    for column in NUMERIC:
        df[column] = pd.to_numeric(df[column], errors="coerce").astype(float)

    for column, allowed in CATEGORICAL.items():
        values = df[column].astype(object)
        df[column] = values.where(values.isin(allowed), np.nan)

    target = df[TARGET].map({"ckd": 1, "notckd": 0})
    if target.isna().any():
        bad = sorted(df.loc[target.isna(), TARGET].dropna().unique().tolist())
        raise DataError(f"Unknown class labels: {bad}" if bad else "Some rows have no class label")
    df[TARGET] = target.astype(int)

    return df.reset_index(drop=True)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    return df[list(FEATURES)], df[TARGET]


def summarise(df: pd.DataFrame) -> dict:
    """Basic facts about the dataset, used in the training report."""
    return {
        "patients": int(len(df)),
        "ckd": int(df[TARGET].sum()),
        "not_ckd": int((df[TARGET] == 0).sum()),
        "missing_by_feature_pct": {
            c: round(float(df[c].isna().mean() * 100), 1) for c in FEATURES if df[c].isna().any()
        },
    }


def _read_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        # Prefer the full dataset; the zip also contains a small header-only file.
        arff = sorted((n for n in names if n.lower().endswith(".arff")),
                      key=lambda n: archive.getinfo(n).file_size, reverse=True)
        csv = [n for n in names if n.lower().endswith(".csv")]
        if arff:
            return parse_arff(archive.read(arff[0]).decode("utf-8", errors="replace"))
        if csv:
            return pd.read_csv(io.BytesIO(archive.read(csv[0])), dtype=str)
        if any(n.lower().endswith(".rar") for n in names):
            raise DataError(
                f"{path.name} contains a .rar archive (that's how UCI ships this dataset). "
                "Extract it (e.g. with The Unarchiver or `unar`) and use chronic_kidney_disease_full.arff. "
                "A copy is already included at data/raw/chronic_kidney_disease_full.arff."
            )
    raise DataError(f"No .arff or .csv file inside {path.name}")
