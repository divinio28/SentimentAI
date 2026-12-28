"""Fixtures partagées.

Deux doublures du modèle sont utilisées pour ne rien télécharger :

- `FakeModel` : un mock aux probabilités fixées, pour tester la logique de l'application ;
- `tiny_model_dir` : un vrai XLM-RoBERTa miniature aux poids aléatoires, enregistré avec les
  mêmes fichiers que le modèle réel. Il exerce le vrai chemin Transformers et PyTorch
  (chargement, tokenisation, inférence), mais ses prédictions n'ont aucun sens.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import pytest

from src.api import SentimentAPI
from src.predictor import SentimentPredictor
from tests.tiny_model import build_tiny_model


class FakeModel:
    """Mock : la classe renvoyée dépend d'un mot-clé convenu pour les tests."""

    labels = ("negative", "neutral", "positive")
    max_tokens = 20
    rows: ClassVar = {"good": [0.05, 0.15, 0.8], "bad": [0.7, 0.2, 0.1]}

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split()) + 2

    def predict_probabilities(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [self.rows.get(text.split()[0], [0.1, 0.75, 0.15]) for text in texts]


@pytest.fixture
def fake_model() -> FakeModel:
    return FakeModel()


@pytest.fixture
def predictor(fake_model: FakeModel) -> SentimentPredictor:
    return SentimentPredictor(
        fake_model, max_characters=100, max_batch_items=5, inference_batch_size=2
    )


@pytest.fixture
def api(predictor: SentimentPredictor) -> SentimentAPI:
    return SentimentAPI(predictor, MODEL_DETAILS)


MODEL_DETAILS = {
    "model_id": "fake/model",
    "revision": None,
    "labels": ["negative", "neutral", "positive"],
    "max_characters": 100,
    "max_tokens": 20,
    "max_batch_items": 5,
    "device": "cpu",
}


@pytest.fixture(scope="session")
def tiny_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return build_tiny_model(tmp_path_factory.mktemp("tiny-xlmr"))
