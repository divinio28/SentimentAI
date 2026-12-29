# Architecture

## Vue d'ensemble

SentimentAI est une application Python à processus unique. Chaque module a une responsabilité et
ne connaît que les modules situés sous lui.

```mermaid
flowchart TD
    app[app.py] --> interface[src/interface.py]
    interface --> api[src/api.py]
    interface --> language[src/language.py]
    api --> predictor[src/predictor.py]
    predictor --> preprocessing[src/preprocessing.py]
    app --> model[src/model.py]
    predictor -. utilise .-> model
    app --> config[config.py]
```

`src/errors.py` est partagé par tous les modules.

| Module | Responsabilité | Dépend de |
|---|---|---|
| `config.py` | Lire et valider les paramètres | bibliothèque standard |
| `src/errors.py` | Définir les erreurs, leurs codes et leurs messages | rien |
| `src/preprocessing.py` | Valider et normaliser un texte | rien |
| `src/model.py` | Charger le modèle, compter les tokens, calculer les probabilités | PyTorch, Transformers |
| `src/predictor.py` | Enchaîner les étapes, gérer les lots | un objet conforme à `SentimentClassifier` |
| `src/api.py` | Structurer les réponses et exposer les endpoints | Gradio |
| `src/language.py` | Traduire l'interface | rien |
| `src/interface.py` | Construire la page et afficher les résultats | Gradio |
| `app.py` | Assembler le tout et lancer le serveur | tous |

## Décisions techniques

### Un seul chargement du modèle

`app.py` charge le modèle une fois, avant de démarrer le serveur. Chaque requête réutilise le même
objet en mémoire.

### Démarrer même sans modèle

Si le chargement échoue, l'application démarre quand même. L'interface et l'API répondent alors par
l'erreur `MODEL_UNAVAILABLE`, et la cause exacte est écrite dans les journaux. Un redémarrage est
nécessaire une fois le problème résolu.

### Des classes lues dans le modèle

Les noms de classes viennent de `config.id2label`. La classe `neutral` n'apparaît donc que si le
modèle la possède, et changer de modèle ne demande pas de modifier le code.

### Refuser plutôt que tronquer

Le modèle accepte 512 tokens. Couper un texte plus long fausserait le résultat sans avertir
l'utilisateur, car la fin d'un avis porte souvent la conclusion. L'application refuse le texte et
indique la limite.

La limite se calcule ainsi : `max_position_embeddings` vaut 514 et, dans la famille RoBERTa, les
positions commencent à `pad_token_id + 1`, soit 2. Il reste 512 positions utilisables.

### Une révision figée

`config.py` fixe l'identifiant de commit du modèle. Tous les déploiements utilisent les mêmes poids,
et une modification ultérieure du dépôt distant n'a aucun effet.

### Un prédicteur indépendant du matériel

`SentimentPredictor` reçoit la fonction d'inférence en paramètre. `app.py` lui transmet une fonction
décorée par `spaces.GPU`, qui obtient un GPU sur un Space ZeroGPU et n'a aucun effet ailleurs. La
validation a lieu avant cet appel : un texte vide ne consomme pas de quota GPU.

### Une API native de Gradio

Les endpoints sont déclarés avec `gr.api`. L'interface et l'API partagent le même processus, la même
file d'attente et les mêmes fonctions. Les événements internes de l'interface sont privés et
n'apparaissent pas dans la documentation de l'API.

## Gestion des erreurs

Toutes les erreurs prévues héritent de `SentimentAIError` et portent un code stable. L'API renvoie
ce code, l'interface s'en sert pour choisir le message traduit. Une exception imprévue est
journalisée côté serveur ; l'utilisateur ne reçoit que `TECHNICAL_ERROR`, sans détail interne.

## Concurrence

Les inférences passent par une file commune qui n'en exécute qu'une à la fois. Sur une machine à
deux cœurs, des calculs simultanés se ralentiraient mutuellement. La file accepte 32 requêtes en
attente.

## Sécurité

- L'application n'a besoin d'aucun secret : le modèle est public. Seul le workflow de déploiement
  utilise un jeton, rangé dans les secrets GitHub.
- Le texte saisi est échappé avant d'être inséré dans la page.
- La taille d'un texte et celle d'un lot sont limitées.
- Les poids sont au format pickle. PyTorch 2.6 et les versions suivantes les lisent par défaut en
  mode restreint (`weights_only`), et la révision est figée.
- L'application n'enregistre pas les textes analysés.
