# Pipeline de traitement

![Pipeline de SentimentAI](images/pipeline.png)

Exemple suivi : `Merci @marie, c'est génial 😍 https://exemple.fr`

## 1. Réception

Le texte arrive par l'interface ou par l'API. Les deux chemins appellent les mêmes méthodes de
`SentimentAPI`.

## 2. Validation

`validate_text` contrôle, dans cet ordre :

1. le type : une chaîne est exigée, sinon `INVALID_TEXT` ;
2. le contenu : au moins un caractère visible, sinon `EMPTY_TEXT`. Des espaces ou des caractères
   invisibles ne suffisent pas ;
3. la longueur : 2 000 caractères au maximum, sinon `TEXT_TOO_LONG`.

## 3. Prétraitement

`preprocess_text` suit la fiche du modèle, avec une légère normalisation :

| Opération | Raison |
|---|---|
| Normalisation Unicode NFC | « é » peut être codé de deux façons ; une seule est gardée |
| Suppression des caractères de contrôle | Ils n'ont pas de sens linguistique |
| Mentions remplacées par `@user` | Convention utilisée à l'entraînement |
| Liens remplacés par `http` | Convention utilisée à l'entraînement |
| Réduction des espaces | Uniformiser l'entrée |

Résultat : `Merci @user c'est génial 😍 http`

La virgule collée à `@marie` disparaît avec la mention, car le remplacement porte sur le mot entier,
comme dans le code des auteurs. Les accents, les majuscules, la ponctuation et les emojis sont
conservés partout ailleurs.

## 4. Tokenisation

SentencePiece découpe le texte en sous-mots, puis les convertit en identifiants. Les marqueurs
`<s>` et `</s>` encadrent la séquence. Au-delà de 512 tokens, l'erreur `TOO_MANY_TOKENS` est levée.

## 5. Inférence

Les identifiants traversent les 12 couches de XLM-RoBERTa. Le modèle renvoie un score brut, ou
*logit*, par classe. Le calcul se fait en mode évaluation et sans gradient.

## 6. Probabilités

La fonction softmax convertit les trois logits en valeurs positives dont la somme vaut 1.

## 7. Classification

La classe la plus probable devient le sentiment. Sa probabilité devient le score de confiance.

## 8. Résultat

La réponse contient le texte, le sentiment, la confiance, les probabilités et la durée totale de
traitement en millisecondes. Sur un Space ZeroGPU, cette durée comprend l'attente du GPU.

## Analyse multiple

Chaque texte est d'abord validé et préparé seul. Les textes valides sont ensuite regroupés par 16
pour l'inférence. Les plus courts sont complétés par des tokens de remplissage, ignorés grâce au
masque d'attention : un texte obtient donc le même résultat seul ou dans un lot, aux arrondis près.
Les textes invalides gardent leur place dans la réponse, avec leur erreur.
