"""Exceptions métier de SentimentAI.

Chaque exception porte un code stable, utilisé par l'API et pour choisir le message
traduit dans l'interface, ainsi que les valeurs à insérer dans ce message.
"""

from __future__ import annotations

from typing import Any


class SentimentAIError(Exception):
    """Classe de base des erreurs prévues par l'application."""

    code = "TECHNICAL_ERROR"
    template = "An unexpected technical error occurred."

    def __init__(self, **params: int | str) -> None:
        self.params = params
        super().__init__(self.template.format(**params))

    def to_dict(self) -> dict[str, Any]:
        """Forme sérialisable, utilisée par l'API et par l'interface."""
        return {"code": self.code, "message": str(self), "details": self.params}


class InvalidTextError(SentimentAIError):
    code = "INVALID_TEXT"
    template = "The input must be a string."


class EmptyTextError(SentimentAIError):
    code = "EMPTY_TEXT"
    template = "The text is empty."


class TextTooLongError(SentimentAIError):
    code = "TEXT_TOO_LONG"
    template = "The text has {actual} characters; the limit is {limit}."


class TooManyTokensError(SentimentAIError):
    code = "TOO_MANY_TOKENS"
    template = "The text has {actual} tokens; the model accepts at most {limit}."


class InvalidBatchError(SentimentAIError):
    code = "INVALID_BATCH"
    template = "The input must be a non-empty list of strings."


class BatchTooLargeError(SentimentAIError):
    code = "BATCH_TOO_LARGE"
    template = "The batch has {actual} texts; the limit is {limit}."


class ModelUnavailableError(SentimentAIError):
    code = "MODEL_UNAVAILABLE"
    template = "The sentiment model is unavailable."


class InferenceError(SentimentAIError):
    code = "INFERENCE_ERROR"
    template = "The model failed to analyse the text."
