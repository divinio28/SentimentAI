"""Orchestration du pipeline : validation, prétraitement, inférence, classification."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from src.errors import (
    BatchTooLargeError,
    InvalidBatchError,
    SentimentAIError,
    TooManyTokensError,
)
from src.preprocessing import preprocess_text, validate_text

InferenceFunction = Callable[[Sequence[str]], list[list[float]]]


class SentimentClassifier(Protocol):
    """Ce que le prédicteur attend d'un modèle."""

    labels: tuple[str, ...]
    max_tokens: int

    def count_tokens(self, text: str) -> int: ...

    def predict_probabilities(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class Prediction:
    """Résultat de l'analyse d'un texte."""

    text: str
    sentiment: str
    confidence: float
    probabilities: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "sentiment": self.sentiment,
            "confidence": self.confidence,
            "probabilities": dict(self.probabilities),
        }


@dataclass(frozen=True)
class Failure:
    """Texte d'un lot qui n'a pas pu être analysé."""

    text: object
    error: SentimentAIError

    def to_dict(self) -> dict[str, Any]:
        return {"text": self.text, "error": self.error.to_dict()}


class SentimentPredictor:
    """Applique le pipeline complet à un texte ou à un lot de textes."""

    def __init__(
        self,
        model: SentimentClassifier,
        max_characters: int,
        max_batch_items: int,
        inference_batch_size: int,
        infer: InferenceFunction | None = None,
    ) -> None:
        self.model = model
        self.max_characters = max_characters
        self.max_batch_items = max_batch_items
        self.inference_batch_size = inference_batch_size
        # `infer` permet d'exécuter le modèle sur un GPU alloué à la demande (ZeroGPU).
        self._infer = infer or model.predict_probabilities

    def predict(self, text: object) -> Prediction:
        """Analyse un texte. Lève une `SentimentAIError` si l'analyse est impossible."""
        original, prepared = self._prepare(text)
        return self._classify(original, self._infer([prepared])[0])

    def predict_batch(self, texts: object) -> list[Prediction | Failure]:
        """Analyse plusieurs textes, dans l'ordre reçu.

        Un texte invalide produit un `Failure` sans interrompre l'analyse des autres.
        """
        items = self._validate_batch(texts)
        results: list[Prediction | Failure | None] = [None] * len(items)
        ready: list[tuple[int, str, str]] = []
        for index, item in enumerate(items):
            try:
                ready.append((index, *self._prepare(item)))
            except SentimentAIError as error:
                results[index] = Failure(item, error)

        for start in range(0, len(ready), self.inference_batch_size):
            chunk = ready[start : start + self.inference_batch_size]
            rows = self._infer([prepared for _, _, prepared in chunk])
            for (index, original, _), row in zip(chunk, rows, strict=True):
                results[index] = self._classify(original, row)
        return [result for result in results if result is not None]

    def _validate_batch(self, texts: object) -> list[object]:
        if not isinstance(texts, list) or not texts:
            raise InvalidBatchError()
        if len(texts) > self.max_batch_items:
            raise BatchTooLargeError(actual=len(texts), limit=self.max_batch_items)
        return texts

    def _prepare(self, text: object) -> tuple[str, str]:
        original = validate_text(text, self.max_characters)
        prepared = preprocess_text(original)
        tokens = self.model.count_tokens(prepared)
        if tokens > self.model.max_tokens:
            raise TooManyTokensError(actual=tokens, limit=self.model.max_tokens)
        return original, prepared

    def _classify(self, text: str, row: Sequence[float]) -> Prediction:
        probabilities = dict(zip(self.model.labels, row, strict=True))
        sentiment = max(probabilities, key=probabilities.__getitem__)
        return Prediction(text, sentiment, probabilities[sentiment], probabilities)
