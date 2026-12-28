"""Point d'entrée de SentimentAI : charge le modèle une seule fois, puis lance l'interface."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import spaces  # doit être importé avant torch pour fonctionner sur ZeroGPU

from config import Settings
from src.api import SentimentAPI
from src.errors import ModelUnavailableError
from src.interface import CSS_PATH, LOGO_PATH, THEME, build_interface
from src.model import SentimentModel
from src.predictor import SentimentPredictor

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

GPU_SECONDS = 15

settings = Settings.from_env()


def load_model() -> SentimentModel | None:
    """Charge le modèle, ou renvoie None pour que l'interface affiche une erreur claire."""
    try:
        return SentimentModel.load(settings.model_id, settings.model_revision)
    except ModelUnavailableError:
        return None


model = load_model()


@spaces.GPU(duration=GPU_SECONDS)
def run_inference(texts: Sequence[str]) -> list[list[float]]:
    """Exécute le modèle. Le décorateur n'a d'effet que sur un Space ZeroGPU."""
    if model is None:
        raise ModelUnavailableError()
    return model.predict_probabilities(texts)


def build_api() -> SentimentAPI:
    details: dict[str, Any] = {
        "model_id": settings.model_id,
        "revision": settings.model_revision,
        "max_characters": settings.max_characters,
        "max_batch_items": settings.max_batch_items,
    }
    if model is None:
        return SentimentAPI(None, details)
    predictor = SentimentPredictor(
        model,
        max_characters=settings.max_characters,
        max_batch_items=settings.max_batch_items,
        inference_batch_size=settings.inference_batch_size,
        infer=run_inference,
    )
    details |= {
        "labels": list(model.labels),
        "max_tokens": model.max_tokens,
        "device": model.device,
    }
    return SentimentAPI(predictor, details)


demo = build_interface(build_api()).queue(max_size=32)

if __name__ == "__main__":
    demo.launch(theme=THEME, css_paths=CSS_PATH, favicon_path=LOGO_PATH)
