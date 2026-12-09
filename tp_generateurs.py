# TP : Générateurs, Itération et Apprentissage
# Idée : lire un fichier trop gros pour la RAM petit à petit (avec yield)
# et entraîner un modèle morceau par morceau (avec partial_fit).

import csv
import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

FICHIER = "massive_transactions.csv"


# ---------------------------------------------------------------
# Partie 1 : lire le CSV ligne par ligne
# ---------------------------------------------------------------
def stream_csv(file_path):
    """Générateur : renvoie (features, target) une ligne à la fois."""
    with open(file_path, "r") as f:
        lecteur = csv.reader(f)
        next(lecteur)  # on saute la ligne d'en-tête (feat_0, ..., target)
        for ligne in lecteur:
            x = np.array(ligne[:-1], dtype=float)  # les 20 colonnes de features
            y = int(float(ligne[-1]))              # la dernière colonne = target
            yield x, y  # on "donne" une ligne, puis la fonction se met en pause


# ---------------------------------------------------------------
# Partie 2 : regrouper les lignes en paquets (batches)
# ---------------------------------------------------------------
def batch_generator(iterator, batch_size=32):
    """Prend un itérateur de (x, y) et renvoie des paquets (X_batch, y_batch)."""
    X_batch, y_batch = [], []
    for x, y in iterator:
        X_batch.append(x)
        y_batch.append(y)
        if len(X_batch) == batch_size:       # le paquet est plein
            yield np.array(X_batch), np.array(y_batch)
            X_batch, y_batch = [], []        # on vide pour le paquet suivant
    # Gestion du bord : s'il reste des lignes, on renvoie un dernier paquet plus petit
    if X_batch:
        yield np.array(X_batch), np.array(y_batch)


# ---------------------------------------------------------------
# Partie 4 : filtrer les lignes invalides à la volée
# ---------------------------------------------------------------
def est_valide(ligne):
    x, y = ligne
    return x[0] != 0  # on considère qu'une transaction avec feat_0 == 0 est du bruit


def stream_filtre(file_path):
    # Expression génératrice : rien n'est chargé, les lignes invalides sont jetées au passage
    return (ligne for ligne in stream_csv(file_path) if est_valide(ligne))


# ---------------------------------------------------------------
# Partie 3 : entraîner le modèle batch par batch
# ---------------------------------------------------------------
def train_streaming_model(file_path, epochs=3, batch_size=1024):
    model = SGDClassifier(loss="log_loss", random_state=42)  # régression logistique
    scaler = StandardScaler()
    classes = np.array([0, 1])
    first_batch = True

    for epoch in range(epochs):
        flux = stream_filtre(file_path)              # 1. le flux de lignes (filtré)
        batches = batch_generator(flux, batch_size)  # 2. le flux de paquets

        for X_batch, y_batch in batches:             # 3. boucle sur les paquets
            scaler.partial_fit(X_batch)              # a. le scaler apprend moyenne / écart-type
            X_scaled = scaler.transform(X_batch)
            if first_batch:                          # b. le modèle apprend
                model.partial_fit(X_scaled, y_batch, classes=classes)
                first_batch = False
            else:
                model.partial_fit(X_scaled, y_batch)

        print(f"Epoch {epoch + 1}/{epochs} terminée")

    return model, scaler


# ---------------------------------------------------------------
# Évaluation simple (elle aussi en streaming, sans tout charger)
# ---------------------------------------------------------------
def evaluer(model, scaler, file_path, batch_size=1024):
    bons, total = 0, 0
    for X_batch, y_batch in batch_generator(stream_csv(file_path), batch_size):
        pred = model.predict(scaler.transform(X_batch))
        bons += (pred == y_batch).sum()
        total += len(y_batch)
    return bons / total


if __name__ == "__main__":
    # Petite démo : un générateur ne calcule rien tant qu'on ne lui demande pas
    g = stream_csv(FICHIER)
    x, y = next(g)
    print("Première ligne :", x[:3], "... target =", y)

    model, scaler = train_streaming_model(FICHIER, epochs=3, batch_size=1024)
    print(f"Accuracy : {evaluer(model, scaler, FICHIER):.4f}")
