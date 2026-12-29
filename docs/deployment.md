# Publication et déploiement

Le code est sur GitHub, l'application s'héberge sur un Space Hugging Face. Le workflow
[deploy.yml](../.github/workflows/deploy.yml) envoie l'un vers l'autre, à la demande.
Tout se fait dans le navigateur.

Dans ce guide, remplacez `VOTRE_COMPTE` par votre identifiant Hugging Face.

## 1. Attendre que la CI soit verte

L'onglet **Actions** de GitHub lance la CI à chaque envoi sur `main` et sur chaque pull request :

- lint et tests hors ligne, sous Python 3.11 et 3.12 ;
- construction de l'image Docker, démarrage du conteneur et vérification que la page répond avec le
  modèle chargé ;
- prédictions du vrai modèle et scores UMSAB, publiés dans le résumé de l'exécution.

**Ne déployez qu'un commit dont toutes les tâches ont réussi.** Le workflow de déploiement ne le
vérifie pas lui-même.

## 2. Choisir le matériel du Space

Conditions relevées en décembre 2026 dans la documentation de Hugging Face
([Spaces](https://huggingface.co/docs/hub/spaces-overview),
[ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)) :

| Compte | Matériel possible pour un Space Gradio |
|---|---|
| Gratuit, e-mail vérifié, plus de 30 jours | ZeroGPU, 2 Spaces au maximum |
| PRO | CPU Basic (2 vCPU, 16 Go) ou ZeroGPU |

Le code est écrit pour les deux, sans modification :

- sur **ZeroGPU**, le décorateur `spaces.GPU` de `app.py` réserve un GPU le temps de l'inférence ;
- sur **CPU**, ce décorateur est sans effet et le modèle s'exécute sur le processeur.

Avec ZeroGPU, chaque visiteur dispose d'un quota quotidien de calcul : 2 minutes sans compte,
5 minutes avec un compte gratuit.

## 3. Créer le Space

1. Ouvrez <https://huggingface.co/new-space>.
2. Nommez-le par exemple `sentiment-ai`, choisissez le SDK **Gradio** et le modèle vierge.
3. Choisissez le matériel (**ZeroGPU** ou **CPU Basic**) et la visibilité **Public**.

Le matériel se change ensuite dans **Settings** du Space.

## 4. Donner à GitHub l'accès au Space

### Créer le jeton

Sur <https://huggingface.co/settings/tokens>, créez un jeton de type **Write**. Copiez-le
directement dans GitHub à l'étape suivante. Ne l'écrivez jamais dans un fichier, un message ou un
commit.

### Ajouter le secret et la variable

Dans le dépôt GitHub : **Settings → Secrets and variables → Actions**.

| Onglet | Bouton | Nom | Valeur |
|---|---|---|---|
| **Secrets** | New repository secret | `HF_TOKEN` | le jeton Hugging Face |
| **Variables** | New repository variable | `HF_SPACE` | `VOTRE_COMPTE/sentiment-ai` |

`HF_SPACE` n'est pas un secret : c'est le nom du Space, sous la forme `compte/nom`, sans
`https://huggingface.co/spaces/`.

## 5. Lancer le déploiement

1. Ouvrez l'onglet **Actions** du dépôt GitHub.
2. Dans la colonne de gauche, choisissez **Déploiement sur Hugging Face Spaces**.
3. Cliquez sur **Run workflow**, gardez la branche `main`, puis confirmez.

Si `HF_TOKEN` ou `HF_SPACE` manque, le workflow s'arrête à la première étape et indique quoi
ajouter. Sinon il exécute `hf upload --repo-type space` avec les fichiers du dépôt, hors `.github/`.

À savoir :

- vérifiez l'orthographe de `HF_SPACE` : si le Space n'existe pas, `hf upload` essaie de le créer ;
- un fichier supprimé du dépôt n'est pas supprimé du Space : retirez-le dans son onglet *Files* ;
- un fichier modifié à la main dans le Space est remplacé au déploiement suivant.

Le Space lit les métadonnées placées en tête du `README.md`, installe `requirements.txt` et
précharge les quatre fichiers utiles du modèle, sans la version TensorFlow.

## 6. Vérifier le déploiement

Un workflow vert signifie que les fichiers sont envoyés, pas que l'application fonctionne. Ne
présentez le lien qu'après ces contrôles :

- [ ] Le Space affiche l'état **Running** et ses journaux ne contiennent pas d'erreur.
- [ ] L'onglet « Modèle et limites » indique le bon modèle et trois classes.
- [ ] Les six exemples donnent un résultat.
- [ ] Un texte vide affiche un message d'erreur.
- [ ] Le changement de langue traduit toute la page.
- [ ] L'API répond : `python examples/example_requests.py VOTRE_COMPTE/sentiment-ai`

## En cas de problème

| Symptôme | Piste |
|---|---|
| Échec de construction | Lire l'onglet *Logs*, vérifier `sdk_version` et `requirements.txt` |
| « Le modèle n'a pas pu être chargé » | Lire les journaux, puis *Settings → Factory rebuild* |
| Quota GPU dépassé | Se connecter à Hugging Face ou attendre le lendemain |
| Premier chargement lent | Le Space était en veille : l'ouvrir avant la soutenance |
| Le workflow échoue avec une erreur 401 ou 403 | Recréer un jeton **Write** et remplacer le secret `HF_TOKEN` |
