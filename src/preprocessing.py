"""Validation et prétraitement des textes.

Le prétraitement reproduit celui de la Model Card (mentions et liens remplacés par
des marqueurs). Les accents, la ponctuation, la casse et les emojis sont conservés :
ils portent une information utile à l'analyse des sentiments.
"""

from __future__ import annotations

import unicodedata

from src.errors import EmptyTextError, InvalidTextError, TextTooLongError

USER_PLACEHOLDER = "@user"
URL_PLACEHOLDER = "http"


def validate_text(text: object, max_characters: int) -> str:
    """Vérifie le type, le contenu et la longueur du texte, puis le renvoie sans
    espaces superflus aux extrémités."""
    if not isinstance(text, str):
        raise InvalidTextError()
    stripped = text.strip()
    if not _has_visible_character(stripped):
        raise EmptyTextError()
    if len(stripped) > max_characters:
        raise TextTooLongError(actual=len(stripped), limit=max_characters)
    return stripped


def preprocess_text(text: str) -> str:
    """Normalise le texte et masque les mentions et les liens."""
    normalized = unicodedata.normalize("NFC", text)
    printable = "".join(
        char if char.isspace() or unicodedata.category(char) != "Cc" else " " for char in normalized
    )
    return " ".join(_mask_token(token) for token in printable.split())


def _mask_token(token: str) -> str:
    if token.startswith("@") and len(token) > 1:
        return USER_PLACEHOLDER
    if token.startswith("http"):
        return URL_PLACEHOLDER
    return token


def _has_visible_character(text: str) -> bool:
    # Catégories Z* (séparateurs) et C* (contrôle, format) : rien de visible.
    return any(unicodedata.category(char)[0] not in "ZC" for char in text)
