import numpy as np

from pellet_monitor.evaluate import budget_threshold, metrics


def test_budget_threshold_does_not_split_tied_scores():
    scores = np.array([0.9, 0.9, 0.6, 0.5, 0.5], dtype=np.float32)
    labels = np.array([True, True, False, False, False])
    threshold = budget_threshold(scores, 0.2)
    assert metrics(labels, scores, threshold)["alerts"] == 0

    threshold = budget_threshold(scores, 0.4)
    result = metrics(labels, scores, threshold)
    assert result["alerts"] == 2
    assert result["recall"] == 1
