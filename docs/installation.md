# Installation

## Prérequis

- Python 3.11 ou 3.12
- Environ 4 Go de mémoire libre et 5 Go d'espace disque
- Un accès à huggingface.co au premier lancement

## Installation avec pip

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py
```

La troisième ligne installe PyTorch pour processeur. Sans elle, pip installe sous Linux une version
CUDA beaucoup plus volumineuse. Sautez-la si vous avez un GPU NVIDIA : l'application l'utilisera
automatiquement.

Le premier lancement télécharge 1,1 Go. Les suivants utilisent le cache local
(`~/.cache/huggingface`) et peuvent se faire hors ligne avec `HF_HUB_OFFLINE=1`.

## Installation avec Docker

```bash
docker build -t sentiment-ai .
docker run --rm -p 7860:7860 -v sentiment-cache:/home/app/.cache sentiment-ai
```

Le volume conserve le modèle entre deux lancements.

## Configuration

| Variable | Défaut | Rôle |
|---|---|---|
| `SENTIMENT_MODEL_ID` | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | Modèle ou dossier local |
| `SENTIMENT_MODEL_REVISION` | commit figé | Révision du modèle |
| `SENTIMENT_MAX_CHARACTERS` | 2000 | Longueur maximale d'un texte |
| `SENTIMENT_MAX_BATCH_ITEMS` | 50 | Nombre maximal de textes par lot |
| `SENTIMENT_INFERENCE_BATCH_SIZE` | 16 | Textes traités ensemble par le modèle |
| `GRADIO_SERVER_PORT` | 7860 | Port du serveur |

Un modèle de remplacement doit être un classifieur de séquences Transformers dont les classes
s'appellent `negative`, `neutral` et `positive`. D'autres noms fonctionnent, mais s'affichent sans
traduction.

## Dépannage

| Symptôme | Solution |
|---|---|
| « Le modèle n'a pas pu être chargé » | Lire la cause dans les journaux, vérifier l'accès à huggingface.co, relancer |
| `tiktoken is required` ou erreur SentencePiece | Installer `sentencepiece` et `protobuf` : `pip install -r requirements.txt` |
| Port 7860 occupé | `GRADIO_SERVER_PORT=7861 python app.py` |
| Processus arrêté pendant le chargement | Libérer de la mémoire |
