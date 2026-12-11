import numpy as np

from speechlab.dataset import CLASSES
from speechlab.evaluation import count_matrix, matrix_summary


def test_confusion_matrix_order_counts_and_maxima():
    predictions = [
        dict(true_id="VC001", pred_id="VC001", status="ok"),
        dict(true_id="VC052", pred_id="VC001", status="ok"),
        dict(true_id="VC001", pred_id="VC003", status="ok"),
        dict(true_id="VC002", pred_id="", status="error"),
        dict(true_id="", pred_id="VC002", status="ok"),
    ]
    matrix = count_matrix(predictions)
    assert matrix.shape == (52, 52)
    assert matrix.sum() == 3
    assert np.trace(matrix) == 1
    assert matrix[51, 0] == 1
    result = matrix_summary(matrix, dict(zip(CLASSES, CLASSES)))
    assert result["most_correct"][0]["class_id"] == "VC001"
    assert result["top_confusions"][1]["true_id"] == "VC052"
