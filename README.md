# TP : Générateurs, Itération et Apprentissage

Détection de fraude sur un fichier trop gros pour la mémoire : on le lit **ligne par ligne** avec des générateurs (`yield`) et on entraîne un `SGDClassifier` **batch par batch** avec `partial_fit`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `generer_donnees.py` | Partie 0 : crée `massive_transactions.csv` (500 000 lignes) |
| `tp_generateurs.py` | Parties 1 à 4 : `stream_csv`, `batch_generator`, filtrage, entraînement |
| `rapport.md` | Partie 5 : réponses aux questions |

## Lancer le TP

```bash
pip install -r requirements.txt
python generer_donnees.py
python tp_generateurs.py
```

Le fichier `massive_transactions.csv` n'est pas sur GitHub (trop lourd) : il est recréé par `generer_donnees.py`.

## Le pipeline en une image

```
fichier CSV ──> stream_csv (1 ligne) ──> filtre feat_0 != 0 ──> batch_generator (1024 lignes) ──> scaler + modèle (partial_fit)
```

Aucune étape ne charge le fichier entier : chaque étape demande la donnée suivante à la précédente seulement quand elle en a besoin.
