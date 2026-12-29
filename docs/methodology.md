# Méthodologie

## 1. Le traitement automatique du langage naturel

Le traitement automatique du langage naturel, ou NLP, regroupe les méthodes qui permettent à un
programme d'exploiter des textes. La difficulté tient à l'ambiguïté : le sens d'un mot dépend de son
contexte, de l'ordre des mots et de l'intention de l'auteur.

Trois familles d'approches se sont succédé pour l'analyse de sentiments :

| Approche | Principe | Limite principale |
|---|---|---|
| Lexiques | Compter les mots positifs et négatifs | Négation et contexte mal gérés |
| Apprentissage classique | Classer des vecteurs de fréquences (TF-IDF, SVM) | Ordre des mots perdu |
| Transformers préentraînés | Représenter chaque mot selon toute la phrase | Coût de calcul, opacité |

SentimentAI utilise la troisième.

## 2. La classification des sentiments

Il s'agit d'une classification supervisée à trois classes. À partir de textes étiquetés par des
humains, le modèle apprend une fonction qui associe à un texte une distribution de probabilité sur
`negative`, `neutral` et `positive`.

La classe neutre fait partie des classes d'origine du modèle. Elle n'est pas déduite d'un seuil.

## 3. La tokenisation

Un réseau de neurones manipule des nombres. La tokenisation découpe le texte en unités, puis associe
à chacune un identifiant.

XLM-RoBERTa utilise SentencePiece et un vocabulaire d'environ 250 000 sous-mots partagé entre les
langues. Un mot fréquent forme un seul token ; un mot rare est découpé en morceaux connus. Cette
méthode a deux avantages : presque aucun mot n'est inconnu, et un même vocabulaire sert au français
et à l'anglais.

## 4. XLM-RoBERTa

### Architecture

XLM-RoBERTa est un encodeur Transformer. La version *base* compte 12 couches et des vecteurs de
dimension 768. Chaque couche combine une attention multi-têtes et un réseau dense.

L'attention calcule, pour chaque token, une moyenne pondérée des informations portées par les autres :

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

Dans « ce film n'est pas mauvais », la représentation de « mauvais » peut ainsi tenir compte de
« pas ».

### Trois étapes d'apprentissage

1. **Préentraînement multilingue.** XLM-R apprend à retrouver des mots masqués dans des textes d'une
   centaine de langues.
2. **Adaptation à Twitter.** Les auteurs de XLM-T poursuivent cet apprentissage sur 198 millions de
   tweets.
3. **Spécialisation.** Le modèle est ajusté à l'analyse de sentiments sur huit langues : arabe,
   anglais, français, allemand, hindi, italien, espagnol et portugais.

SentimentAI réutilise le modèle issu de la troisième étape. **Le projet n'entraîne pas de modèle** :
son apport porte sur l'intégration, la validation, l'API, l'interface, les tests et l'évaluation.

## 5. Le calcul des probabilités

Pour un texte, le modèle produit trois logits $z_1, z_2, z_3$. La fonction softmax les convertit :

$$p_i = \frac{e^{z_i}}{\sum_{j=1}^{3} e^{z_j}}$$

La classe prédite est $\hat{y} = \arg\max_i p_i$ et le score de confiance vaut $\max_i p_i$.

Ce score n'est pas une probabilité d'exactitude. Les réseaux profonds sont souvent mal calibrés :
parmi des prédictions à 90 % de confiance, la part de bonnes réponses peut être différente de 90 %.

## 6. Le choix du modèle

| Critère | `cardiffnlp/twitter-xlm-roberta-base-sentiment` | `lxyuan/distilbert-base-multilingual-cased-sentiments-student` |
|---|---|---|
| Classes | 3, dont neutre | 3, dont neutre |
| Français et anglais | Oui | Oui |
| Évaluation sur annotations humaines | Oui, article LREC 2022 | Non indiquée sur la fiche |
| Taille | 1,1 Go | Environ deux fois moins de paramètres |
| Licence | **Non déclarée** | Apache-2.0 |

Le premier est retenu, car ses performances en français ont été mesurées et publiées. Le second
reste utilisable en changeant une variable d'environnement, si une licence explicite est exigée.

## 7. Évaluation

### Mesure

UMSAB est un jeu de tweets équilibré : 870 textes de test par langue, soit 290 par classe. La mesure
principale est le macro-F1, moyenne des F1 des trois classes. Un tirage au hasard obtiendrait
environ 33 %.

$$F_1 = \frac{2 \cdot VP}{2 \cdot VP + FP + FN}$$

### Résultats publiés par les auteurs

Macro-F1 moyen sur trois entraînements, en configuration multilingue :

| Langue | XLM-R | XLM-T |
|---|---|---|
| Anglais | 68,52 | 70,63 |
| Français | 70,52 | 71,18 |

Source : Barbieri et al., LREC 2022. Ces valeurs décrivent la méthode des auteurs. Elles **n'ont pas
été mesurées par ce projet** et peuvent différer légèrement de celles du modèle publié.

### Résultats mesurés par ce projet

Mesure du 29 décembre 2026 dans GitHub Actions, avec `python -m scripts.evaluate`, sur le modèle et
la révision utilisés par l'application. Valeurs en pourcentage :

| Langue | Textes | Exactitude | Macro-F1 | F1 négatif | F1 neutre | F1 positif |
|---|---|---|---|---|---|---|
| Français | 870 | 73,91 | 73,70 | 80,92 | 69,30 | 70,88 |
| Anglais | 870 | 73,22 | 73,01 | 78,95 | 63,23 | 76,84 |

Trois observations :

- Les performances sont proches dans les deux langues, et nettement supérieures au hasard (33 %).
- La classe négative est la mieux reconnue. La classe neutre est la plus faible en français comme en
  anglais.
- Les scores dépassent légèrement ceux de l'article. La comparaison reste indicative : l'article
  donne une moyenne de trois entraînements, alors que cette mesure porte sur un seul modèle publié.

### Vérification de l'intégration

Pour « Good night 😊 », l'application retrouve les probabilités publiées sur la fiche du modèle
(positif 0,7673, neutre 0,2015, négatif 0,0313) à 0,005 près. Le prétraitement et la tokenisation
sont donc conformes à ceux des auteurs sur cet exemple.

### Exemples de démonstration

| Texte | Attendu | Prédit | Confiance |
|---|---|---|---|
| J'adore cette application, elle est vraiment excellente ! | positif | positif | 0,9573 |
| **Je suis allé à l'université aujourd'hui.** | **neutre** | **positif** | **0,5489** |
| Ce service est vraiment mauvais. | négatif | négatif | 0,9664 |
| What a wonderful day, I am so happy 😊 | positif | positif | 0,9496 |
| The meeting starts at 3 pm in room 12. | neutre | neutre | 0,8130 |
| I am very disappointed, nothing works. | négatif | négatif | 0,9546 |

Le deuxième exemple est une erreur du modèle. Elle est cohérente avec la faiblesse mesurée sur la
classe neutre, et la confiance de 0,55 signale une hésitation. L'exemple est conservé dans
l'interface pour montrer cette limite, et le test d'intégration le déclare comme erreur connue.

## 8. Limites et biais

- **Domaine.** Le modèle a vu surtout des tweets : phrases courtes, langage familier, emojis. Les
  résultats sur des avis longs ou des textes professionnels peuvent être moins bons.
- **Erreurs fréquentes.** Avec une exactitude proche de 74 %, il faut s'attendre à environ une erreur
  sur quatre sur ce type de tweets, surtout pour les textes neutres.
- **Langage figuré.** L'ironie et le sarcasme exigent souvent un contexte absent du texte.
- **Sentiments mêlés.** « Bon produit, livraison catastrophique » reçoit une seule classe.
- **Subjectivité.** Des annotateurs humains ne sont pas toujours d'accord, surtout sur le neutre.
- **Biais sociaux.** Des noms, des groupes ou des dialectes peuvent influencer la prédiction si les
  données d'entraînement les associaient à un sentiment. Ce projet n'a pas mesuré ces biais.
- **Évolution de la langue.** Les tweets de préentraînement datent de 2018 à 2020. Les expressions
  plus récentes peuvent être mal comprises.

## Références

- F. Barbieri, L. Espinosa Anke, J. Camacho-Collados.
  [XLM-T: Multilingual Language Models in Twitter for Sentiment Analysis and Beyond](https://aclanthology.org/2022.lrec-1.27).
  LREC 2022.
- A. Conneau et al.
  [Unsupervised Cross-lingual Representation Learning at Scale](https://arxiv.org/abs/1911.02116).
  ACL 2020.
- A. Vaswani et al. [Attention Is All You Need](https://arxiv.org/abs/1706.03762). NeurIPS 2017.
- C. Guo et al. [On Calibration of Modern Neural Networks](https://arxiv.org/abs/1706.04599).
  ICML 2017.
