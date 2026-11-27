from ckd.data import clean
from ckd.models import BASELINE
from ckd.stability import repeated_evaluation, summary_markdown
from tests.synthetic import make_raw_rows


def test_repeated_evaluation_reports_one_row_per_seed():
    df = clean(make_raw_rows(n=150, seed=7))

    runs = repeated_evaluation(df, seeds=[1, 2], folds=3)

    assert list(runs["seed"]) == [1, 2]
    assert BASELINE not in set(runs["model"])
    assert runs["accuracy"].between(0, 1).all()
    assert {"missed_ckd", "false_alarms"} <= set(runs.columns)

    text = summary_markdown(runs, test_size=30)
    assert "| Accuracy |" in text and "| ROC-AUC |" in text
    assert "Across all 60 test predictions" in text
