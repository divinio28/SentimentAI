"""API publique de SentimentAI, exposée par les mécanismes natifs de Gradio."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

import gradio as gr

from src.errors import ModelUnavailableError, SentimentAIError
from src.predictor import Prediction, SentimentPredictor

logger = logging.getLogger(__name__)

INFERENCE_QUEUE = "inference"


class SentimentAPI:
    """Fonctions exposées aux applications clientes.

    `predictor` vaut `None` lorsque le modèle n'a pas pu être chargé : l'API reste alors
    joignable et répond par l'erreur MODEL_UNAVAILABLE.
    """

    def __init__(self, predictor: SentimentPredictor | None, model_details: dict[str, Any]) -> None:
        self._predictor = predictor
        self._model_details = model_details

    def predict(self, text: str) -> dict[str, Any]:
        """Analyse un texte et renvoie sa classe, son score et toutes les probabilités."""
        started = time.perf_counter()
        prediction = self._require_predictor().predict(text)
        return {**prediction.to_dict(), "processing_time_ms": _elapsed_ms(started)}

    def predict_batch(self, texts: list[str]) -> dict[str, Any]:
        """Analyse une liste de textes. Un texte invalide n'interrompt pas les autres."""
        started = time.perf_counter()
        results = self._require_predictor().predict_batch(texts)
        succeeded = sum(isinstance(result, Prediction) for result in results)
        return {
            "count": len(results),
            "succeeded": succeeded,
            "failed": len(results) - succeeded,
            "results": [result.to_dict() for result in results],
            "processing_time_ms": _elapsed_ms(started),
        }

    def model_info(self) -> dict[str, Any]:
        """Décrit le modèle chargé, ses classes et les limites d'entrée."""
        return {"available": self._predictor is not None, **self._model_details}

    def _require_predictor(self) -> SentimentPredictor:
        if self._predictor is None:
            raise ModelUnavailableError()
        return self._predictor


def register_endpoints(api: SentimentAPI) -> None:
    """Déclare les endpoints publics. À appeler dans un contexte `gr.Blocks`."""

    def predict(text: str) -> dict:
        return _with_api_errors(lambda: api.predict(text))

    def predict_batch(texts: list[str]) -> dict:
        return _with_api_errors(lambda: api.predict_batch(texts))

    def model_info() -> dict:
        return api.model_info()

    gr.api(
        predict,
        api_name="predict",
        api_description="Analyse the sentiment of one text (French or English).",
        concurrency_id=INFERENCE_QUEUE,
        concurrency_limit=1,
    )
    gr.api(
        predict_batch,
        api_name="predict_batch",
        api_description="Analyse the sentiment of a list of texts.",
        concurrency_id=INFERENCE_QUEUE,
        concurrency_limit=1,
    )
    gr.api(
        model_info,
        api_name="model_info",
        api_description="Describe the loaded model, its classes and the input limits.",
    )


def _with_api_errors(call: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Convertit les exceptions en erreurs Gradio lisibles, sans détail interne."""
    try:
        return call()
    except SentimentAIError as error:
        raise gr.Error(f"[{error.code}] {error}", print_exception=False) from error
    except gr.Error:  # par exemple un quota ZeroGPU épuisé
        raise
    except Exception as error:
        logger.exception("Erreur inattendue dans l'API")
        fallback = SentimentAIError()
        raise gr.Error(f"[{fallback.code}] {fallback}", print_exception=False) from error


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
