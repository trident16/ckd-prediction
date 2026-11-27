import zipfile

import numpy as np
import pandas as pd
import pytest

from ckd.data import DataError, clean, load_dataset, parse_arff, split_features_target, summarise
from ckd.schema import CATEGORICAL, FEATURES, NUMERIC, TARGET
from tests.synthetic import make_arff, make_raw_rows


def test_messy_arff_is_parsed_and_cleaned(tmp_path):
    path = tmp_path / "chronic_kidney_disease_full.arff"
    path.write_text(make_arff(n=30))

    df = load_dataset(path)

    assert df.shape == (30, len(FEATURES) + 1)
    assert set(df[TARGET].unique()) <= {0, 1}
    for column, allowed in CATEGORICAL.items():
        assert set(df[column].dropna().unique()) <= set(allowed), column
    for column in NUMERIC:
        assert df[column].dtype == float, column


def test_question_marks_become_missing_values():
    raw = make_raw_rows(n=10)
    raw.loc[0, "hemo"] = "?"
    raw.loc[1, "htn"] = "?"

    df = clean(raw)

    assert np.isnan(df.loc[0, "hemo"])
    assert pd.isna(df.loc[1, "htn"])


def test_stray_whitespace_and_case_are_removed():
    raw = make_raw_rows(n=5)
    raw.loc[0, "dm"] = "\tyes"
    raw.loc[1, "dm"] = " No "
    raw.loc[2, TARGET] = "ckd\t"

    df = clean(raw)

    assert df.loc[0, "dm"] == "yes"
    assert df.loc[1, "dm"] == "no"
    assert df.loc[2, TARGET] == 1


def test_unexpected_category_values_become_missing():
    raw = make_raw_rows(n=5)
    raw.loc[0, "appet"] = "excellent"

    assert pd.isna(clean(raw).loc[0, "appet"])


def test_kaggle_csv_column_names_are_accepted(tmp_path):
    raw = make_raw_rows(n=12).rename(columns={"wbcc": "wc", "rbcc": "rc", "class": "classification"})
    raw.insert(0, "id", range(12))
    path = tmp_path / "kidney_disease.csv"
    raw.to_csv(path, index=False)

    df = load_dataset(path)

    assert "wbcc" in df.columns and "id" not in df.columns
    assert len(df) == 12


def test_uci_zip_download_is_read(tmp_path):
    path = tmp_path / "chronic+kidney+disease.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Chronic_Kidney_Disease/chronic_kidney_disease.info.txt", "info")
        archive.writestr("Chronic_Kidney_Disease/chronic_kidney_disease.arff", "@relation x\n@data\n")
        archive.writestr("Chronic_Kidney_Disease/chronic_kidney_disease_full.arff", make_arff(n=20))

    assert len(load_dataset(path)) == 20


def test_zip_with_only_a_rar_inside_explains_what_to_do(tmp_path):
    path = tmp_path / "chronic+kidney+disease.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("Chronic_Kidney_Disease.rar", b"Rar!\x1a\x07\x00")

    with pytest.raises(DataError, match="contains a .rar archive"):
        load_dataset(path)


def test_unknown_labels_and_missing_columns_are_errors():
    raw = make_raw_rows(n=5)
    raw.loc[0, TARGET] = "maybe"
    with pytest.raises(DataError, match="Unknown class labels"):
        clean(raw)

    with pytest.raises(DataError, match="Missing columns: hemo"):
        clean(make_raw_rows(n=5).drop(columns=["hemo"]))


def test_rows_with_wrong_field_count_are_reported():
    with pytest.raises(DataError, match="Expected 25 values"):
        parse_arff("@data\n1,2,3\n")


def test_summary_and_split():
    df = clean(make_raw_rows(n=50))

    X, y = split_features_target(df)
    summary = summarise(df)

    assert list(X.columns) == list(FEATURES)
    assert summary["patients"] == 50
    assert summary["ckd"] + summary["not_ckd"] == 50
    assert all(0 < pct < 100 for pct in summary["missing_by_feature_pct"].values())
