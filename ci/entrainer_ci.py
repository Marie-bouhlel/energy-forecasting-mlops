import shutil
import sys

import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Même préparation et mêmes réglages que le champion (essai-3)
df = pd.read_csv("data/energy_data.csv")
df["type_jour"] = df["type_jour"].map({"Ouvre": 0, "Samedi": 1, "Dimanche": 2})
X = df[["temperature_prevue", "type_jour", "occupation_prevue", "conso_veille"]]
y = df["consommation_kwh"]
X_train, X_test, y_train, y_test = X[:400], X[400:], y[:400], y[400:]

model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
model.fit(X_train, y_train)
mae = mean_absolute_error(y_test, model.predict(X_test))
print(f"MAE = {mae:.1f} kWh")

# Contrôle qualité : un modèle trop mauvais arrête le pipeline
if mae > 20:
    sys.exit("MAE superieure a 20 kWh : modele refuse")

# save_model refuse d'écrire dans un dossier non vide
shutil.rmtree("api/model", ignore_errors=True)
mlflow.sklearn.save_model(model, "api/model", serialization_format="cloudpickle")
print("Modele ecrit dans api/model")