---
title: SentimentAI
emoji: 💬
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
pinned: false
license: mit
short_description: Analyse de sentiments en français et en anglais
models:
  - cardiffnlp/twitter-xlm-roberta-base-sentiment
preload_from_hub:
  - cardiffnlp/twitter-xlm-roberta-base-sentiment config.json,pytorch_model.bin,sentencepiece.bpe.model,special_tokens_map.json f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8
---

# SentimentAI

Application web et API d'analyse automatique des sentiments dans les textes français et anglais.
Projet final de Master 1 Informatique.

Pour un texte donné, SentimentAI renvoie une classe (`negative`, `neutral` ou `positive`), un score
de confiance et la probabilité de chaque classe. Tous les résultats proviennent d'un modèle
Transformer préentraîné ; aucune règle conditionnelle ne le remplace.

## Démarrage rapide

**Dans le navigateur, sans rien installer** (compte GitHub nécessaire) :
[ouvrir le projet dans Codespaces](https://codespaces.new/divinio28/SentimentAI), puis coller dans le terminal :

```bash
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python app.py
```

Quand la notification du port 7860 apparaît, cliquer sur **Open in Browser**.
Le premier lancement télécharge le modèle (1,1 Go) et prend quelques minutes.

**Sur un ordinateur** : voir la section [Installation](#installation).

## Problématique

Les avis, commentaires et messages sont trop nombreux pour être lus un par un. Compter des mots
positifs et négatifs ne suffit pas : « pas mauvais » est plutôt favorable, et le sens d'un mot
dépend de sa phrase. Comment classer automatiquement le sentiment d'un texte, dans deux langues,
avec un seul modèle et en rendant visible son incertitude ?

## Objectifs

- Intégrer un modèle multilingue préentraîné dans un pipeline NLP complet.
- Rendre ce pipeline accessible par une interface bilingue et par une API.
- Afficher toutes les probabilités, pas seulement la classe retenue.
- Garder un code modulaire, testé et reproductible, et documenter ses limites.

## Fonctionnement

![Pipeline de SentimentAI](docs/images/pipeline.png)

Le texte est validé, normalisé, découpé en tokens, puis lu par XLM-RoBERTa. Une fonction softmax
transforme les scores de sortie en probabilités. Les détails sont dans
[docs/pipeline.md](docs/pipeline.md) et la théorie dans [docs/methodology.md](docs/methodology.md).

## Technologies

| Outil | Rôle |
|---|---|
| Python 3.11 ou 3.12 | Langage |
| PyTorch | Calcul du réseau de neurones |
| Hugging Face Transformers | Chargement du modèle et du tokenizer |
| SentencePiece, Protobuf | Lecture du vocabulaire du modèle |
| Gradio | Interface web et API |
| pytest, Ruff | Tests et qualité du code |
| Docker | Image de l'application |
| GitHub Actions | Intégration continue et déploiement |
| Hugging Face Spaces | Hébergement |

## Architecture

```
SentimentAI/
├── app.py                  Point d'entrée : charge le modèle une fois, lance Gradio
├── config.py               Paramètres et variables d'environnement
├── src/
│   ├── preprocessing.py    Validation et normalisation du texte
│   ├── model.py            Chargement du modèle, tokenisation, inférence
│   ├── predictor.py        Enchaînement du pipeline, texte seul ou lot
│   ├── api.py              Endpoints publics
│   ├── interface.py        Interface Gradio
│   ├── language.py         Traductions et exemples
│   └── errors.py           Erreurs et codes associés
├── scripts/evaluate.py     Mesure des performances sur UMSAB
├── tests/                  Tests unitaires et d'intégration
├── examples/               Exemples d'appels à l'API
├── docs/                   Documentation technique et académique
└── assets/                 Logo et feuille de style
```

Les choix de conception sont expliqués dans [docs/architecture.md](docs/architecture.md).

## Installation

Il faut Python 3.11 ou 3.12, environ 4 Go de mémoire libre et une connexion Internet au premier
lancement, pour télécharger le modèle (1,1 Go).

```bash
git clone https://github.com/divinio28/SentimentAI.git
cd SentimentAI
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Voir [docs/installation.md](docs/installation.md) pour Docker, la configuration et le dépannage.

## Exécution locale

```bash
python app.py
```

L'application est disponible sur <http://127.0.0.1:7860>.

## Utilisation de l'interface

- **Analyse d'un texte** : saisissez un texte ou cliquez sur un exemple.
- **Analyse multiple** : saisissez un texte par ligne, 50 au maximum. Une ligne invalide affiche son
  erreur sans bloquer les autres.
- **Modèle et limites** : modèle chargé, méthode et précautions.
- **Langue** : le sélecteur change la langue de l'interface, jamais le modèle. Un texte anglais
  peut être analysé depuis l'interface française.

## Utilisation de l'API

| Endpoint | Entrée | Sortie |
|---|---|---|
| `/predict` | `text` (chaîne) | Sentiment, confiance, probabilités, durée |
| `/predict_batch` | `texts` (liste de chaînes) | Compteurs et un résultat par texte |
| `/model_info` | aucune | Modèle, révision, classes, limites |

### Python

```python
from gradio_client import Client

client = Client("http://127.0.0.1:7860")
result = client.predict(text="J'adore cette application !", api_name="/predict")
```

Un script complet se trouve dans [examples/example_requests.py](examples/example_requests.py).

### HTTP

L'appel se fait en deux temps : l'envoi renvoie un identifiant, puis la lecture donne le résultat.

```bash
curl -X POST http://127.0.0.1:7860/gradio_api/call/v2/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "J'\''adore cette application !"}'
# {"event_id": "..."}

curl -N http://127.0.0.1:7860/gradio_api/call/predict/EVENT_ID
```

### Structure de la réponse

Valeurs **illustratives**, qui montrent seulement le format :

```json
{
  "text": "J'adore cette application !",
  "sentiment": "positive",
  "confidence": 0.95,
  "probabilities": {"negative": 0.02, "neutral": 0.03, "positive": 0.95},
  "processing_time_ms": 120.0
}
```

### Erreurs

Le message commence par un code stable, par exemple `[EMPTY_TEXT] The text is empty.`

| Code | Cause |
|---|---|
| `EMPTY_TEXT` | Aucun caractère visible |
| `INVALID_TEXT` | L'entrée n'est pas une chaîne |
| `TEXT_TOO_LONG` | Plus de 2 000 caractères |
| `TOO_MANY_TOKENS` | Plus de 512 tokens |
| `INVALID_BATCH` | Liste absente ou vide |
| `BATCH_TOO_LARGE` | Plus de 50 textes |
| `MODEL_UNAVAILABLE` | Modèle non chargé |
| `INFERENCE_ERROR` | Échec du calcul |
| `TECHNICAL_ERROR` | Erreur imprévue |

Dans `/predict_batch`, un texte invalide contient un objet `error` (`code`, `message`, `details`) et
les autres textes sont analysés normalement.

## Tests

```bash
pip install -r requirements-dev.txt
pytest                       # tests hors ligne, sans téléchargement
pytest -m integration -s     # vrai modèle : 1,1 Go au premier lancement
ruff check . && ruff format --check .
```

Les tests hors ligne utilisent un mock et un XLM-RoBERTa miniature aux poids aléatoires. Ils
vérifient la mécanique, pas la qualité des prédictions. Les tests d'intégration chargent le vrai
modèle et comparent un score à celui que publient ses auteurs.

La CI exécute ces contrôles, puis construit l'image Docker, la démarre et vérifie que la page
répond.

## Évaluation

```bash
python -m scripts.evaluate
```

Le script calcule l'exactitude et le macro-F1 sur le jeu de test public UMSAB, soit 870 tweets par
langue, et enregistre `reports/evaluation.md`. Résultats mesurés le 29 décembre 2026 dans GitHub
Actions, en pourcentage :

| Langue | Textes | Exactitude | Macro-F1 | F1 négatif | F1 neutre | F1 positif |
|---|---|---|---|---|---|---|
| Français | 870 | 73,91 | 73,70 | 80,92 | 69,30 | 70,88 |
| Anglais | 870 | 73,22 | 73,01 | 78,95 | 63,23 | 76,84 |

L'analyse de ces résultats et les scores publiés par les auteurs figurent dans
[docs/methodology.md](docs/methodology.md).

## Déploiement

Le workflow [deploy.yml](.github/workflows/deploy.yml), lancé à la main depuis l'onglet **Actions**,
envoie le dépôt vers un Space Hugging Face. Il demande le secret `HF_TOKEN` et la variable
`HF_SPACE`. La procédure, y compris les conditions liées au type de compte, est décrite dans
[docs/deployment.md](docs/deployment.md).

## Contribuer

La marche à suivre (fork, branche, tests, pull request) est dans [CONTRIBUTING.md](CONTRIBUTING.md).

## Limites du modèle

- Il a été entraîné sur des tweets : les textes longs, techniques ou littéraires en sont éloignés.
- L'ironie, le sarcasme et les sentiments mêlés sont souvent mal interprétés.
- Le score de confiance mesure la certitude du modèle, pas la probabilité d'avoir raison.
- Le modèle peut reproduire des biais présents dans ses données d'entraînement.
- L'application vise le français et l'anglais. D'autres langues peuvent fonctionner, mais elles
  n'ont pas été évaluées ici.

Ces résultats ne doivent pas servir à prendre une décision concernant une personne.

## Licence

Le code est publié sous [licence MIT](LICENSE).

**Le modèle n'est pas couvert par cette licence.** Sa fiche Hugging Face ne déclare aucune licence.
Le dépôt de code des auteurs ([cardiffnlp/xlm-t](https://github.com/cardiffnlp/xlm-t)) est sous
Apache-2.0 et signale que des restrictions peuvent s'appliquer aux données. Ce projet ne
redistribue pas les poids : ils sont téléchargés depuis Hugging Face. Pour un usage autre
qu'universitaire, contactez les auteurs ou choisissez un autre modèle avec `SENTIMENT_MODEL_ID`.

## Référence

F. Barbieri, L. Espinosa Anke, J. Camacho-Collados.
[XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond](https://aclanthology.org/2022.lrec-1.27).
LREC 2022.
