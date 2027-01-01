from week4day1 import evaluate_metrics


def test_evaluate_metrics():
    df = evaluate_metrics([1, 0, 1, 0], [0.9, 0.1, 0.8, 0.2])
    row = df.iloc[0]
    assert row["precision"] == 1.0
    assert row["recall"] == 1.0
    assert row["auc"] == 1.0