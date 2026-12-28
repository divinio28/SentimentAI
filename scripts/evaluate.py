"""Évalue le modèle configuré sur le jeu de test public UMSAB (français et anglais).

Usage, depuis la racine du projet : python -m scripts.evaluate
Le rapport est affiché et enregistré dans reports/evaluation.md.
"""

from __future__ import annotations

import urllib.request
from collections.abc import Sequence
from pathlib import Path

from config import Settings
from src.model import SentimentModel
from src.predictor import Prediction, SentimentPredictor

DATA_COMMIT = "874214d64d96599eb869a033c22ec2cc57d19256"
DATA_URL = "https://raw.githubusercontent.com/cardiffnlp/xlm-t/{commit}/data/sentiment/{path}"
LANGUAGES = ("french", "english")
CLASSES = ("negative", "neutral", "positive")  # ordre des étiquettes 0, 1, 2 d'UMSAB
REJECTED = "rejected"
REPORT_PATH = Path("reports/evaluation.md")


def download_lines(path: str) -> list[str]:
    url = DATA_URL.format(commit=DATA_COMMIT, path=path)
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read().decode("utf-8").rstrip("\n").split("\n")


def load_test_set(language: str) -> tuple[list[str], list[str]]:
    texts = download_lines(f"{language}/test_text.txt")
    labels = [CLASSES[int(line)] for line in download_lines(f"{language}/test_labels.txt")]
    if len(texts) != len(labels):
        raise ValueError(f"{language} : {len(texts)} textes pour {len(labels)} étiquettes")
    return texts, labels


def f1_by_class(expected: Sequence[str], predicted: Sequence[str]) -> dict[str, float]:
    """F1 de chaque classe : 2·VP / (2·VP + FP + FN)."""
    scores = {}
    for label in CLASSES:
        true_positives = sum(e == p == label for e, p in zip(expected, predicted, strict=True))
        total = expected.count(label) + predicted.count(label)
        scores[label] = 2 * true_positives / total if total else 0.0
    return scores


def predict_all(predictor: SentimentPredictor, texts: list[str]) -> list[str]:
    predicted = []
    for start in range(0, len(texts), predictor.max_batch_items):
        results = predictor.predict_batch(texts[start : start + predictor.max_batch_items])
        predicted += [r.sentiment if isinstance(r, Prediction) else REJECTED for r in results]
    return predicted


def main() -> None:
    settings = Settings.from_env()
    predictor = SentimentPredictor(
        SentimentModel.load(settings.model_id, settings.model_revision),
        settings.max_characters,
        settings.max_batch_items,
        settings.inference_batch_size,
    )
    lines = [
        "# Évaluation sur UMSAB (jeu de test)",
        "",
        f"Modèle : `{settings.model_id}`, révision `{settings.model_revision or 'main'}`.",
        "",
        "| Langue | Textes | Refusés | Exactitude | Macro-F1 | F1 nég. | F1 neutre | F1 pos. |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for language in LANGUAGES:
        texts, expected = load_test_set(language)
        predicted = predict_all(predictor, texts)
        scores = f1_by_class(expected, predicted)
        accuracy = sum(e == p for e, p in zip(expected, predicted, strict=True)) / len(expected)
        values = [accuracy, sum(scores.values()) / len(scores), *scores.values()]
        cells = " | ".join(f"{value * 100:.2f}" for value in values)
        lines.append(f"| {language} | {len(texts)} | {predicted.count(REJECTED)} | {cells} |")

    report = "\n".join(lines) + "\n"
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
