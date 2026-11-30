
"""Tests for the Fake Review Detector evaluation."""

import joblib
import pytest
from pathlib import Path

from evaluation import calculate_metrics

MODEL_DIR = Path(__file__).resolve().parents[1] / "models"


def test_perfect_predictions():
    actual = ["CG", "OR", "CG", "OR"]
    predicted = ["CG", "OR", "CG", "OR"]

    result = calculate_metrics(actual, predicted)

    assert result["accuracy"] == 1.0
    assert result["f1_weighted"] == 1.0


def test_partial_predictions():
    actual = ["CG", "OR", "CG", "OR"]
    predicted = ["CG", "OR", "OR", "OR"]

    result = calculate_metrics(actual, predicted)

    assert result["accuracy"] == 0.75
    assert 0 <= result["precision_weighted"] <= 1
    assert 0 <= result["recall_weighted"] <= 1
    assert 0 <= result["f1_weighted"] <= 1


def test_all_wrong_predictions():
    actual = ["CG", "OR", "CG", "OR"]
    predicted = ["OR", "CG", "OR", "CG"]

    result = calculate_metrics(actual, predicted)

    assert result["accuracy"] == 0.0
    assert result["f1_weighted"] == 0.0


def test_metrics_output():
    actual = ["CG", "OR"]
    predicted = ["CG", "OR"]

    result = calculate_metrics(actual, predicted)

    expected = [
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "precision_weighted",
        "recall_weighted",
        "f1_weighted",
    ]

    for metric in expected:
        assert metric in result


@pytest.mark.parametrize("model_name", [
    "lr_model.pkl",
    "svm_model.pkl",
])
def test_saved_model_predictions(model_name):
    model = joblib.load(MODEL_DIR / model_name)
    test_data = joblib.load(MODEL_DIR / "test_data.pkl")

    X_test = test_data["X_test"]
    y_test = test_data["y_test"]

    predictions = model.predict(X_test[:10])

    assert len(predictions) == 10
    assert set(predictions).issubset(set(y_test))

