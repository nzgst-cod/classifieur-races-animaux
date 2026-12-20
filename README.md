# Classifieur de races de chats et de chiens

Reconnaissance de **10 races** à partir d'une photo, par transfert d'apprentissage.

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nzgst-cod/classifieur-races-animaux/blob/main/classifieur_races_animaux.ipynb)

Races : Abyssinian, Bengal, Birman, Persian, Siamese (chats) ; beagle, boxer, pug, samoyed, shiba inu (chiens).

## Résultat

| Modèle | Exactitude |
|---|---|
| Hasard (10 classes équilibrées) | environ 0,10 |
| Validation croisée à 5 plis (999 images) | 0,965 |
| **Test final : modèle retenu (997 images)** | **0,965 (962/997)**, intervalle approximatif à 95 % : 0,953 à 0,976 |
| Test : réseau ré-entraîné (modèle secondaire) | 0,956 |

Le modèle retenu est ResNet18 pré-entraîné sur ImageNet, **figé**, utilisé comme extracteur de 512 caractéristiques, suivi d'une régression logistique régularisée (`C = 0,001`). Il a été choisi **avant** d'ouvrir le jeu de test, car sa performance en validation était équivalente à celle du réseau ré-entraîné, avec un modèle plus simple et moins de surapprentissage.

## Données

- **Oxford-IIIT Pet** : O. M. Parkhi, A. Vedaldi, A. Zisserman, C. V. Jawahar, *Cats and Dogs*, IEEE CVPR, 2012.
- - Licence : Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0). Les droits d'auteur des images restent à leurs propriétaires d'origine. Source officielle : https://www.robots.ox.ac.uk/~vgg/data/pets/
- Seules 10 races sur 37 sont utilisées : 999 images pour l'entraînement et la validation (100 par race, 99 pour le Siamese), 997 pour le test.
- Les images ne sont **pas** incluses dans ce dépôt : le notebook les télécharge (environ 800 Mo).

## Méthode

1. **Données** : choix des 10 races, découpage entraînement/validation stratifié (80/20, graine 42).
2. **Embeddings** : redimensionnement du petit côté à 256 px, recadrage central 224 × 224, normalisation ImageNet, puis ResNet18 sans sa dernière couche.
3. **Modèle de référence** : régression logistique (validation : 0,945 ; entraînement : 1,000, donc un léger surapprentissage).
4. **Réglage de `C`** par validation croisée à 5 plis, avec une règle écrite à l'avance (règle de l'erreur-type) : les six valeurs testées sont statistiquement indiscernables, on retient la plus régularisée.
5. **Analyse des erreurs** : matrice de confusion, paires confondues, images mal classées, confiance du modèle.
6. **Test final**, ouvert une seule fois.
7. **Modèle secondaire** : fine-tuning du dernier bloc du réseau (0,956 sur le test, équivalent dans la marge d'erreur).

## Ce que montrent les erreurs

- 35 erreurs sur 997 au test, dont 30 chez les chats, toutes vers une autre race de chat.
- Deux paires concentrent l'essentiel : **Abyssinian et Bengal**, **Birman et Siamese**. Elles apparaissaient déjà en validation croisée, ce qui indique une vraie difficulté.
- Les confusions isolées de 2 ou 3 cas changent d'un jeu à l'autre : elles relèvent du hasard.

## Limites

- Un animal d'une **autre race** reçoit quand même une réponse parmi les 10 races, parfois avec une confiance au-dessus du seuil.
- Les probabilités ne sont pas calibrées : « 34 % » ne signifie pas que le modèle a raison une fois sur trois.
- Le recadrage central coupe parfois l'animal.
- Certaines photos sont ambiguës (animal petit, caché ou sombre). Quelques pelages paraissent atypiques pour leur race : **hypothèse non vérifiée** d'éventuelles erreurs d'étiquette.
- ImageNet contient déjà certaines de ces races, ce qui a pu avantager le réseau pré-entraîné.
- Le seuil de confiance (0,4) est un compromis choisi sur des prédictions hors-pli, pas sur le jeu de test.

## Reproduire

**Dans Google Colab** : ouvrir le notebook avec le bouton ci-dessus, puis « Exécution, Tout exécuter ». Aucun accès à Google Drive n'est nécessaire.

**En local** :

```
pip install -r requirements.txt
jupyter notebook classifieur_races_animaux.ipynb
```

Le modèle retenu est enregistré dans `models/clf_final.joblib` (environ 41 Ko). Pour le recharger, utiliser **scikit-learn 1.6.1**.

## Démo

Démo en ligne : https://classifieur-races-animaux-2nbxbmcmborsyndgmatgcf.streamlit.app/

L'application se met en veille après une période sans visite : le premier chargement peut être lent. Elle tourne sur processeur, avec ResNet18 exporté au format ONNX (onnxruntime), donc sans PyTorch. Ne dépose pas de photos de personnes.


## Contenu du dépôt

classifieur_races_animaux.ipynb   notebook complet
demo/streamlit_app.py             application Streamlit
demo/requirements.txt             dépendances de la démo
models/clf_final.joblib           classifieur retenu
models/resnet18_extractor.onnx    extracteur ResNet18 exporté en ONNX
requirements.txt                  dépendances du notebook

## Licence et attribution

- **Données** : The Oxford-IIIT Pet Dataset, distribué sous licence CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Ce dépôt ne contient aucune image du jeu de données : le notebook les télécharge depuis la source.
- **Citation** :

```bibtex
@InProceedings{parkhi12a,
  author    = "Omkar M. Parkhi and Andrea Vedaldi and Andrew Zisserman and C. V. Jawahar",
  title     = "Cats and Dogs",
  booktitle = "IEEE Conference on Computer Vision and Pattern Recognition",
  year      = "2012",
}
```

- **Code et notebook** : licence MIT (voir le fichier `LICENSE`).

## Auteur

NZE Gaston H. : https://nzgst-cod.github.io
