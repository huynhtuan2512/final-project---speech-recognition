import numpy as np

from speechlab.analysis import project_covariance
from speechlab.report import table


def test_projected_diagonal_covariance():
    components = np.array([[1, 0, 0], [0, 1, 1]]) / np.array([[1], [np.sqrt(2)]])
    result = project_covariance(components, np.array([2, 3, 5]))
    np.testing.assert_allclose(result, [[2, 0], [0, 4]])


def test_dashboard_escapes_dataset_text():
    markup = table(["<file>"], [["<script>recording</script>"]], "predictions")
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup
    assert 'id="predictions"' in markup
