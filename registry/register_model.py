import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")

# Meilleur run = la plus petite MAE
runs = mlflow.search_runs(experiment_names=["energy-forecasting"], order_by=["metrics.mae ASC"])
best = runs.iloc[0]
run_id = best["run_id"]
print("Meilleur run :", best["tags.mlflow.runName"], "| id :", run_id[:8], "...")

result = mlflow.register_model(f"runs:/{run_id}/model", "energy-model")
print("Modele enregistre : energy-model | version", result.version)

client = MlflowClient()
client.set_registered_model_alias("energy-model", "champion", result.version)
print("Alias 'champion' -> version", result.version)