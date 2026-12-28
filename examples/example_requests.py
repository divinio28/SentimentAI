"""Exemples d'appels à l'API de SentimentAI.

Lancez d'abord l'application (python app.py), puis : python examples/example_requests.py
Pour un Space : python examples/example_requests.py utilisateur/sentiment-ai
"""

from __future__ import annotations

import json
import sys

from gradio_client import Client
from gradio_client.exceptions import AppError

DEFAULT_SERVER = "http://127.0.0.1:7860"


def show(title: str, payload: object) -> None:
    print(f"\n# {title}\n{json.dumps(payload, ensure_ascii=False, indent=2)}")


def main() -> None:
    client = Client(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_SERVER, verbose=False)

    show("Informations sur le modèle", client.predict(api_name="/model_info"))
    show(
        "Analyse individuelle",
        client.predict(text="J'adore cette application !", api_name="/predict"),
    )
    show(
        "Analyse multiple, avec un texte vide",
        client.predict(texts=["This is terrible.", ""], api_name="/predict_batch"),
    )
    try:
        client.predict(text="", api_name="/predict")
    except AppError as error:
        show("Erreur attendue pour un texte vide", str(error))


if __name__ == "__main__":
    main()
