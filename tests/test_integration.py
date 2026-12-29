"""Tests sur le vrai modèle, à lancer avec : pytest -m integration -s

Ils téléchargent environ 1,1 Go au premier lancement et échouent si le modèle est inaccessible.
"""

import pytest

from config import DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION
from src.language import EXAMPLES
from src.model import SentimentModel
from src.predictor import SentimentPredictor

pytestmark = pytest.mark.integration

# Erreur réelle du modèle, documentée dans docs/methodology.md : il répond « positive » (0,55).
# L'exemple reste dans la démonstration, car il illustre une limite connue.
KNOWN_MODEL_ERRORS = {"Je suis allé à l'université aujourd'hui."}


@pytest.fixture(scope="module")
def real_predictor():
    model = SentimentModel.load(DEFAULT_MODEL_ID, DEFAULT_MODEL_REVISION)
    return SentimentPredictor(model, 2000, 50, 16)


def test_model_really_has_three_classes(real_predictor):
    assert real_predictor.model.labels == ("negative", "neutral", "positive")
    assert real_predictor.model.max_tokens == 512


def test_scores_match_the_official_model_card(real_predictor):
    """Référence publiée par les auteurs pour « Good night 😊 »."""
    probabilities = real_predictor.predict("Good night 😊").probabilities
    expected = {"positive": 0.7673, "neutral": 0.2015, "negative": 0.0313}
    assert probabilities == pytest.approx(expected, abs=0.005)


@pytest.mark.parametrize(("text", "expected"), EXAMPLES)
def test_demo_examples(real_predictor, text, expected):
    prediction = real_predictor.predict(text)
    print(f"\n{prediction.sentiment:<9} {prediction.confidence:.4f}  {text}")
    if text in KNOWN_MODEL_ERRORS:
        pytest.xfail(f"erreur connue du modèle : {prediction.sentiment} au lieu de {expected}")
    assert prediction.sentiment == expected
