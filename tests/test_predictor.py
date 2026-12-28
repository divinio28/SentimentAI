import pytest

from src.errors import (
    BatchTooLargeError,
    EmptyTextError,
    InferenceError,
    InvalidBatchError,
    InvalidTextError,
    TooManyTokensError,
)
from src.model import SentimentModel
from src.predictor import Failure, Prediction, SentimentPredictor


@pytest.mark.parametrize(
    ("text", "sentiment", "confidence"),
    [("good app", "positive", 0.8), ("bad app", "negative", 0.7), ("an app", "neutral", 0.75)],
)
def test_most_probable_class_is_selected(predictor, text, sentiment, confidence):
    prediction = predictor.predict(text)
    assert prediction.sentiment == sentiment
    assert prediction.confidence == confidence == max(prediction.probabilities.values())


def test_original_text_is_returned_but_the_model_gets_the_prepared_one(predictor, fake_model):
    prediction = predictor.predict("  good @marie  ")
    assert prediction.text == "good @marie"
    assert fake_model.calls == [["good @user"]]


@pytest.mark.parametrize(("value", "error"), [("", EmptyTextError), (None, InvalidTextError)])
def test_invalid_input_never_reaches_the_model(predictor, fake_model, value, error):
    with pytest.raises(error):
        predictor.predict(value)
    assert fake_model.calls == []


def test_too_many_tokens_is_refused_rather_than_truncated(predictor, fake_model):
    with pytest.raises(TooManyTokensError) as caught:
        predictor.predict("a " * 30)
    assert caught.value.params == {"actual": 32, "limit": 20}
    assert fake_model.calls == []


def test_batch_keeps_order_and_isolates_failures(predictor, fake_model):
    results = predictor.predict_batch(["good", "", "bad", None, "other"])
    assert [type(result) for result in results] == [
        Prediction,
        Failure,
        Prediction,
        Failure,
        Prediction,
    ]
    assert [results[i].sentiment for i in (0, 2, 4)] == ["positive", "negative", "neutral"]
    assert [results[i].error.code for i in (1, 3)] == ["EMPTY_TEXT", "INVALID_TEXT"]
    assert fake_model.calls == [["good", "bad"], ["other"]]


@pytest.mark.parametrize("value", [[], None, "good", {"a": 1}])
def test_invalid_batch_is_rejected(predictor, value):
    with pytest.raises(InvalidBatchError):
        predictor.predict_batch(value)


def test_batch_size_limit(predictor):
    assert len(predictor.predict_batch(["good"] * 5)) == 5
    with pytest.raises(BatchTooLargeError):
        predictor.predict_batch(["good"] * 6)


def test_inference_errors_are_propagated(fake_model):
    def broken(_):
        raise InferenceError()

    predictor = SentimentPredictor(fake_model, 100, 5, 2, infer=broken)
    with pytest.raises(InferenceError):
        predictor.predict("good")


def test_full_pipeline_with_a_real_network(tiny_model_dir):
    """Transformers et PyTorch réels, poids aléatoires : seule la mécanique est vérifiée."""
    predictor = SentimentPredictor(SentimentModel.load(str(tiny_model_dir)), 2000, 50, 16)
    texts = ["J'adore cette application 😊", "This service is bad."]
    batch = predictor.predict_batch(texts)
    for text, from_batch in zip(texts, batch, strict=True):
        single = predictor.predict(text)
        assert single.sentiment == from_batch.sentiment
        assert single.probabilities == pytest.approx(from_batch.probabilities, abs=1e-5)
