import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# Le serveur MLflow lancé par Docker Compose (port publié 5000)
mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("energy-docker")

# Même préparation et mêmes réglages que le champion (essai-3)
df = pd.read_csv("data/energy_data.csv")
df["type_jour"] = df["type_jour"].map({"Ouvre": 0, "Samedi": 1, "Dimanche": 2})
X = df[["temperature_prevue", "type_jour", "occupation_prevue", "conso_veille"]]
y = df["consommation_kwh"]
X_train, X_test, y_train, y_test = X[:400], X[400:], y[:400], y[400:]

with mlflow.start_run(run_name="champion-docker"):
    model = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    mae = mean_absolute_error(y_test, model.predict(X_test))
    mlflow.log_metric("mae", mae)
    info = mlflow.sklearn.log_model(model, name="model", registered_model_name="energy-model",
                                    serialization_format="cloudpickle")

version = info.registered_model_version
MlflowClient().set_registered_model_alias("energy-model", "champion", version)
print(f"Version {version} enregistree avec l'alias champion (MAE = {mae:.1f} kWh)")