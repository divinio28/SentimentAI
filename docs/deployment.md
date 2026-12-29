# Publication et déploiement

Dans les commandes, remplacez `VOTRE_COMPTE` par votre identifiant Hugging Face.

## 1. Publier sur GitHub

Le code est publié sur <https://github.com/divinio28/SentimentAI>. Pour envoyer une modification :

```bash
git add .
git commit -m "Décrire la modification"
git push
```

L'onglet **Actions** lance deux tâches. La première exécute le lint et les tests hors ligne. La
seconde télécharge le vrai modèle, vérifie ses prédictions et publie les scores UMSAB dans le résumé
de l'exécution. **Attendez que les deux réussissent avant de déployer.**

## 2. Choisir le matériel du Space

Conditions relevées en décembre 2026 dans la documentation de Hugging Face
([Spaces](https://huggingface.co/docs/hub/spaces-overview),
[ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu)) :

| Compte | Matériel possible pour un Space Gradio |
|---|---|
| Gratuit, e-mail vérifié, plus de 30 jours | ZeroGPU, 2 Spaces au maximum |
| PRO | CPU Basic (2 vCPU, 16 Go) ou ZeroGPU |

Le code fonctionne sur les deux sans modification. Avec ZeroGPU, chaque visiteur dispose d'un quota
quotidien de calcul : 2 minutes sans compte, 5 minutes avec un compte gratuit.

## 3. Créer le Space

1. Ouvrez <https://huggingface.co/new-space>.
2. Nommez-le `sentiment-ai`, choisissez le SDK **Gradio**, le modèle vierge et le matériel.
3. Rendez-le public.

## 4. Envoyer les fichiers

Créez un jeton d'accès en écriture dans les paramètres de votre compte. Ne l'écrivez jamais dans un
fichier du projet.

```bash
pip install -U huggingface_hub
hf auth login
git clone https://github.com/divinio28/SentimentAI.git sentiment-ai-space
hf upload VOTRE_COMPTE/sentiment-ai sentiment-ai-space . --repo-type space
```

Partir d'un clone neuf évite d'envoyer un environnement virtuel ou des fichiers locaux. La commande
`hf upload` convient mieux qu'un `git push` direct, car elle gère elle-même les images PNG.

Le Space lit les métadonnées placées en tête du `README.md`, installe `requirements.txt` et
précharge les quatre fichiers utiles du modèle, sans la version TensorFlow.

## 5. Vérifier le déploiement

Ne présentez le lien qu'après ces contrôles :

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
