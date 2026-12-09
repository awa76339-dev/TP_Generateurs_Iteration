# Rapport : Générateurs et apprentissage hors mémoire

## 1. Mémoire : pourquoi `yield` est-il indispensable ici ?

Une **liste** Python garde **tous** ses éléments en mémoire en même temps.
Lire 50 Go dans une liste, c'est vouloir mettre 50 Go dans 8 Go de RAM : le programme plante.

Un **générateur** (fonction avec `yield`) ne produit **qu'un élément à la fois**.
À chaque `yield`, il donne une ligne puis se met en pause jusqu'à la demande suivante.
En mémoire, on n'a donc jamais plus qu'**une ligne** (ou un batch de 1024 lignes), quelle que soit la taille du fichier.

| | Liste | Générateur |
|---|---|---|
| Mémoire | tout le fichier | une ligne / un batch |
| Calcul | tout de suite | seulement quand on le demande (*lazy*) |
| Parcours | autant de fois qu'on veut | une seule fois (il faut le recréer à chaque epoch) |

## 2. Performance : le `SGDClassifier` converge-t-il aussi bien ?

Pas tout à fait, pour deux raisons :

- **L'ordre des données** : le modèle apprend batch après batch. Si les données sont rangées dans un certain ordre (par exemple toutes les fraudes à la fin), il est influencé par les derniers batches vus. Avec tout le dataset en mémoire, on pourrait le mélanger complètement.
- **Le learning rate** : la descente de gradient stochastique avance par petits pas calculés sur un batch, pas sur toutes les données. Le résultat est donc plus « bruité » et dépend du réglage du pas d'apprentissage.

On s'approche quand même d'un bon résultat en faisant plusieurs **epochs** (passages sur le fichier).

## 3. Scaling : `MinMaxScaler` vs `StandardScaler`

- Le **`MinMaxScaler`** a besoin du **minimum et du maximum** de toutes les données. Sur un flux infini, on ne les connaît jamais : une nouvelle valeur plus grande peut arriver à tout moment, et toutes les valeurs déjà transformées deviennent fausses (elles sortent de [0, 1]). Une seule valeur extrême suffit aussi à tout écraser.
- Le **`StandardScaler` avec `partial_fit`** met à jour la moyenne et l'écart-type au fur et à mesure. C'est une **approximation** : les premiers batches sont normalisés avec une moyenne calculée sur peu de données, qui n'est pas encore la vraie moyenne globale. Plus on avance, plus l'estimation se rapproche de la vraie valeur.
