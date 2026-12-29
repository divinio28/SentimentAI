"""Traductions de l'interface (français et anglais).

Il s'agit uniquement de la langue de l'interface : le modèle accepte un texte français
ou anglais quelle que soit la langue affichée.
"""

from __future__ import annotations

from typing import Any, Final

DEFAULT_LANGUAGE: Final = "fr"
LANGUAGE_CHOICES: Final[list[tuple[str, str]]] = [("Français", "fr"), ("English", "en")]

TRANSLATIONS: Final[dict[str, dict[str, str]]] = {
    "fr": {
        "tagline": "Analyse automatique des sentiments dans les textes français et anglais.",
        "language_label": "Langue de l'interface",
        "tab_single": "Analyse d'un texte",
        "tab_batch": "Analyse multiple",
        "tab_about": "Modèle et limites",
        "input_label": "Texte à analyser",
        "input_placeholder": "Écrivez ou collez un texte en français ou en anglais…",
        "analyze_button": "Analyser le sentiment",
        "clear_button": "Effacer",
        "examples_label": "Exemples à essayer (analysés en direct par le modèle)",
        "example_text": "Texte",
        "example_tone": "Ton attendu",
        "result_empty": "Le résultat de l'analyse s'affichera ici.",
        "result_heading": "Sentiment détecté",
        "confidence": "Score de confiance",
        "probabilities": "Probabilités par classe",
        "analyzed_text": "Texte analysé",
        "duration": "Temps de traitement :",
        "batch_label": "Textes à analyser, un par ligne",
        "batch_placeholder": "Un texte par ligne…",
        "batch_info": "{limit} textes au maximum. Les lignes vides sont ignorées.",
        "batch_button": "Analyser les textes",
        "batch_table": "Résultats",
        "batch_summary": "{succeeded} texte(s) analysé(s), {failed} en erreur, en {duration} ms.",
        "column_text": "Texte",
        "column_sentiment": "Sentiment",
        "column_confidence": "Confiance",
        "positive": "Positif",
        "neutral": "Neutre",
        "negative": "Négatif",
        "error_heading": "Analyse impossible",
        "TECHNICAL_ERROR": "Une erreur technique est survenue. Réessayez dans un instant.",
        "INVALID_TEXT": "L'entrée doit être un texte.",
        "EMPTY_TEXT": "Le texte est vide. Saisissez au moins un mot ou un emoji.",
        "TEXT_TOO_LONG": (
            "Le texte contient {actual} caractères, pour une limite de {limit}. Raccourcissez-le."
        ),
        "TOO_MANY_TOKENS": (
            "Le texte produit {actual} tokens, alors que le modèle en accepte {limit}. "
            "Raccourcissez-le."
        ),
        "INVALID_BATCH": "Saisissez au moins un texte, un par ligne.",
        "BATCH_TOO_LARGE": "Vous avez saisi {actual} textes, pour une limite de {limit}.",
        "MODEL_UNAVAILABLE": (
            "Le modèle n'a pas pu être chargé. Vérifiez la connexion à Hugging Face, "
            "puis redémarrez l'application."
        ),
        "INFERENCE_ERROR": "Le modèle n'a pas réussi à analyser ce texte. Réessayez.",
        "about": """
### À propos du projet

SentimentAI est un projet de Master 1 Informatique. Il attribue à un texte l'une des classes
prévues par un modèle Transformer multilingue, avec la probabilité de chaque classe.

### Modèle utilisé

{model_table}

### Méthode

Le texte est validé, normalisé, découpé en tokens, puis transmis au réseau de neurones.
Une fonction softmax convertit les scores de sortie en probabilités. La classe la plus probable
est retenue et sa probabilité sert de score de confiance.

### Limites

- **Score de confiance.** Il mesure la certitude du modèle, pas la probabilité que la réponse
  soit juste. Un modèle peut se tromper avec un score élevé.
- **Domaine.** Le modèle par défaut a été entraîné sur des tweets. Les textes longs, techniques
  ou littéraires s'éloignent de ces données.
- **Langage figuré.** L'ironie, le sarcasme et les sentiments mêlés sont souvent mal interprétés.
- **Biais.** Le modèle peut reproduire des biais présents dans ses données d'entraînement.
- **Langues.** L'application vise le français et l'anglais. Changer la langue de l'interface
  ne change pas le modèle.

N'utilisez pas ces résultats pour prendre une décision concernant une personne.
""",
        "model_id": "Modèle",
        "model_revision": "Révision",
        "model_classes": "Classes",
        "model_limits": "Limite d'entrée",
        "model_limits_value": "{characters} caractères et {tokens} tokens",
        "model_device": "Matériel",
        "model_down": "**Le modèle n'est pas chargé.** Les analyses sont indisponibles.",
    },
    "en": {
        "tagline": "Automatic sentiment analysis for French and English texts.",
        "language_label": "Interface language",
        "tab_single": "Single text",
        "tab_batch": "Multiple texts",
        "tab_about": "Model and limits",
        "input_label": "Text to analyse",
        "input_placeholder": "Type or paste a text in English or French…",
        "analyze_button": "Analyse sentiment",
        "clear_button": "Clear",
        "examples_label": "Examples to try (analysed live by the model)",
        "example_text": "Text",
        "example_tone": "Expected tone",
        "result_empty": "The analysis result will appear here.",
        "result_heading": "Detected sentiment",
        "confidence": "Confidence score",
        "probabilities": "Probability per class",
        "analyzed_text": "Analysed text",
        "duration": "Processing time:",
        "batch_label": "Texts to analyse, one per line",
        "batch_placeholder": "One text per line…",
        "batch_info": "Up to {limit} texts. Blank lines are ignored.",
        "batch_button": "Analyse texts",
        "batch_table": "Results",
        "batch_summary": "{succeeded} text(s) analysed, {failed} failed, in {duration} ms.",
        "column_text": "Text",
        "column_sentiment": "Sentiment",
        "column_confidence": "Confidence",
        "positive": "Positive",
        "neutral": "Neutral",
        "negative": "Negative",
        "error_heading": "Analysis not possible",
        "TECHNICAL_ERROR": "A technical error occurred. Try again in a moment.",
        "INVALID_TEXT": "The input must be a text.",
        "EMPTY_TEXT": "The text is empty. Enter at least one word or emoji.",
        "TEXT_TOO_LONG": "The text has {actual} characters; the limit is {limit}. Shorten it.",
        "TOO_MANY_TOKENS": (
            "The text produces {actual} tokens, but the model accepts {limit}. Shorten it."
        ),
        "INVALID_BATCH": "Enter at least one text, one per line.",
        "BATCH_TOO_LARGE": "You entered {actual} texts; the limit is {limit}.",
        "MODEL_UNAVAILABLE": (
            "The model could not be loaded. Check the connection to Hugging Face, "
            "then restart the application."
        ),
        "INFERENCE_ERROR": "The model failed to analyse this text. Try again.",
        "about": """
### About the project

SentimentAI is a first-year Master's project in Computer Science. It assigns a text one of the
classes defined by a multilingual Transformer model, with the probability of each class.

### Model in use

{model_table}

### Method

The text is validated, normalised, split into tokens, then passed to the neural network.
A softmax function turns the output scores into probabilities. The most likely class is kept,
and its probability is the confidence score.

### Limits

- **Confidence score.** It measures how certain the model is, not how likely the answer is to be
  right. A model can be wrong with a high score.
- **Domain.** The default model was trained on tweets. Long, technical or literary texts are
  far from that data.
- **Figurative language.** Irony, sarcasm and mixed feelings are often misread.
- **Bias.** The model may reproduce biases found in its training data.
- **Languages.** The application targets French and English. Changing the interface language does
  not change the model.

Do not use these results to make a decision about a person.
""",
        "model_id": "Model",
        "model_revision": "Revision",
        "model_classes": "Classes",
        "model_limits": "Input limit",
        "model_limits_value": "{characters} characters and {tokens} tokens",
        "model_device": "Hardware",
        "model_down": "**The model is not loaded.** Analyses are unavailable.",
    },
}

# (texte, classe attendue par un lecteur humain) : aucun résultat n'est enregistré ici.
EXAMPLES: Final[list[tuple[str, str]]] = [
    ("J'adore cette application, elle est vraiment excellente !", "positive"),
    ("Je suis allé à l'université aujourd'hui.", "neutral"),
    ("Ce service est vraiment mauvais.", "negative"),
    ("What a wonderful day, I am so happy 😊", "positive"),
    ("The meeting starts at 3 pm in room 12.", "neutral"),
    ("I am very disappointed, nothing works.", "negative"),
]


def translate(language: str, key: str, **params: object) -> str:
    """Renvoie le texte `key` dans la langue demandée, avec ses paramètres."""
    text = TRANSLATIONS[language][key]
    return text.format(**params) if params else text


def translate_label(language: str, label: str) -> str:
    """Traduit une classe du modèle, ou la renvoie telle quelle si elle est inconnue."""
    return TRANSLATIONS[language].get(label, label)


def translate_error(language: str, error: dict[str, Any]) -> str:
    """Traduit une erreur sérialisée par `SentimentAIError.to_dict`."""
    return translate(language, error["code"], **error["details"])