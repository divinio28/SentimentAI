# Contribuer à SentimentAI

Les corrections et les améliorations sont bienvenues, par pull request.

## 1. Fork

Cliquez sur **Fork** sur la [page du dépôt](https://github.com/divinio28/SentimentAI), puis clonez
votre copie (remplacez `VOTRE_COMPTE` par votre identifiant GitHub) :

```bash
git clone https://github.com/VOTRE_COMPTE/SentimentAI.git
cd SentimentAI
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
```

## 2. Branche

Travaillez dans une branche dédiée, une par sujet :

```bash
git switch -c correction/description-courte
```

## 3. Tests

Avant chaque envoi, ces commandes doivent réussir :

```bash
ruff check . && ruff format --check . && pytest
```

Ajoutez un test pour tout changement de comportement. `pytest` fonctionne hors ligne. Si vous
touchez au modèle, au prétraitement ou à l'évaluation, lancez aussi `pytest -m integration -s`, qui
télécharge le vrai modèle (1,1 Go).

## 4. Pull request

```bash
git push -u origin correction/description-courte
```

Ouvrez ensuite une pull request vers `main`. Décrivez ce qui change et pourquoi. La CI doit être
verte avant la fusion.

Ne mettez jamais de jeton ni de mot de passe dans le code, les fichiers ou les messages de commit.
N'annoncez que des résultats que vous avez mesurés.
