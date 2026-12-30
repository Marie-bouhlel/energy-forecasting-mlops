import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = MlflowClient()

# Le modèle le plus faible : essai-2
runs = mlflow.search_runs(experiment_names=["energy-forecasting"],
                          filter_string="tags.mlflow.runName = 'essai-2'")
v = mlflow.register_model(f"runs:/{runs.iloc[0]['run_id']}/model", "energy-model")
print("Nouvelle version creee :", v.version)

actuel = client.get_model_version_by_alias("energy-model", "champion")
print("Champion actuel : version", actuel.version)

client.set_registered_model_alias("energy-model", "champion", v.version)
print("Apres deplacement : champion -> version",
      client.get_model_version_by_alias("energy-model", "champion").version)

client.set_registered_model_alias("energy-model", "champion", actuel.version)
print("Apres retour : champion -> version",
      client.get_model_version_by_alias("energy-model", "champion").version)