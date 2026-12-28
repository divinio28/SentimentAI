import pytest

from scripts.evaluate import REJECTED, f1_by_class, predict_all


def test_f1_by_class_on_a_hand_computed_case():
    expected = ["positive", "positive", "negative", "neutral"]
    predicted = ["positive", "negative", "negative", REJECTED]
    assert f1_by_class(expected, predicted) == pytest.approx(
        {"negative": 2 / 3, "neutral": 0.0, "positive": 2 / 3}
    )


def test_rejected_texts_are_counted_as_errors(predictor):
    assert predict_all(predictor, ["good"] * 6 + [""]) == ["positive"] * 6 + [REJECTED]
