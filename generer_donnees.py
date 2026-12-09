# Partie 0 : on fabrique un "gros" fichier CSV de 500 000 transactions
# (on fait comme s'il faisait 50 Go et qu'on ne pouvait pas le charger en entier).

import pandas as pd
from sklearn.datasets import make_classification

# 95 % de transactions normales (0) et 5 % de fraudes (1)
X, y = make_classification(n_samples=500000, n_features=20, n_informative=10,
                           n_classes=2, weights=[0.95, 0.05], random_state=42)

df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(20)])
df["target"] = y
df.to_csv("massive_transactions.csv", index=False)
print("Données générées : massive_transactions.csv")
