"""Configuration centrale de SentimentAI.

Chaque valeur peut être surchargée par une variable d'environnement, ce qui permet
d'adapter le déploiement sans modifier le code.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

DEFAULT_MODEL_ID = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
# Révision figée : garantit la reproductibilité et évite de charger des poids modifiés.
DEFAULT_MODEL_REVISION = "f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8"


@dataclass(frozen=True)
class Settings:
    """Paramètres d'exécution de l'application."""

    model_id: str = DEFAULT_MODEL_ID
    model_revision: str | None = DEFAULT_MODEL_REVISION
    max_characters: int = 2000
    max_batch_items: int = 50
    inference_batch_size: int = 16

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Construit la configuration à partir des variables d'environnement."""
        env = os.environ if env is None else env
        model_id = env.get("SENTIMENT_MODEL_ID") or DEFAULT_MODEL_ID
        # La révision par défaut n'a de sens que pour le modèle par défaut.
        default_revision = DEFAULT_MODEL_REVISION if model_id == DEFAULT_MODEL_ID else None
        return cls(
            model_id=model_id,
            model_revision=env.get("SENTIMENT_MODEL_REVISION") or default_revision,
            max_characters=_positive_int(env, "SENTIMENT_MAX_CHARACTERS", cls.max_characters),
            max_batch_items=_positive_int(env, "SENTIMENT_MAX_BATCH_ITEMS", cls.max_batch_items),
            inference_batch_size=_positive_int(
                env, "SENTIMENT_INFERENCE_BATCH_SIZE", cls.inference_batch_size
            ),
        )


def _positive_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw = env.get(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} doit être un entier, valeur reçue : {raw!r}") from exc
    if value < 1:
        raise ValueError(f"{name} doit être supérieur ou égal à 1, valeur reçue : {value}")
    return value
