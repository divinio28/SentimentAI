"""Chargement du modèle préentraîné et calcul des probabilités."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import torch
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from src.errors import InferenceError, ModelUnavailableError

logger = logging.getLogger(__name__)

# Dans la famille RoBERTa, les positions commencent après l'indice de remplissage.
_ROBERTA_LIKE_TYPES = {"roberta", "xlm-roberta", "camembert"}


class SentimentModel:
    """Tokenizer et classifieur, gardés en mémoire pour toute la durée de l'application."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        network: PreTrainedModel,
        model_id: str,
        revision: str | None = None,
        device: str = "cpu",
    ) -> None:
        self.tokenizer = tokenizer
        self.network = network.to(device).eval()
        self.model_id = model_id
        self.revision = revision
        self.device = device
        id2label = network.config.id2label
        self.labels: tuple[str, ...] = tuple(
            id2label[index].lower() for index in range(network.config.num_labels)
        )
        self.max_tokens = _max_input_tokens(network, tokenizer)

    @classmethod
    def load(cls, model_id: str, revision: str | None = None) -> SentimentModel:
        """Charge le modèle depuis Hugging Face, le cache local ou un dossier."""
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info("Chargement de %s (révision %s) sur %s", model_id, revision, device)
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
            network = AutoModelForSequenceClassification.from_pretrained(
                model_id, revision=revision, dtype=torch.float32
            )
            return cls(tokenizer, network, model_id, revision, device)
        except Exception as exc:  # réseau, fichier absent, poids corrompus, mémoire...
            logger.exception("Échec du chargement du modèle %s", model_id)
            raise ModelUnavailableError() from exc

    def count_tokens(self, text: str) -> int:
        """Nombre de tokens produits, marqueurs de début et de fin inclus."""
        return len(self.tokenizer(text, verbose=False)["input_ids"])

    def predict_probabilities(self, texts: Sequence[str]) -> list[list[float]]:
        """Renvoie, pour chaque texte, une probabilité par classe dans l'ordre de `labels`."""
        try:
            encoded = self.tokenizer(list(texts), padding=True, return_tensors="pt")
            with torch.inference_mode():
                logits = self.network(**encoded.to(self.device)).logits
                return torch.softmax(logits, dim=-1).cpu().tolist()
        except Exception as exc:
            logger.exception("Échec de l'inférence")
            raise InferenceError() from exc


def _max_input_tokens(network: PreTrainedModel, tokenizer: PreTrainedTokenizerBase) -> int:
    config = network.config
    limit = config.max_position_embeddings
    if config.model_type in _ROBERTA_LIKE_TYPES:
        limit -= config.pad_token_id + 1
    # Sans tokenizer_config.json, model_max_length vaut une valeur géante : min() l'écarte.
    return min(limit, tokenizer.model_max_length)
