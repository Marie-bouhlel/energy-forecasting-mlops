
import mlflow
import mlflow.sklearn
import pandas as pd

# 1. Retrouver le meilleur run
runs = mlflow.search_runs(
    experiment_names=["energy-forecasting"],
    order_by=["metrics.mae ASC"]
)

if runs.empty:
    raise ValueError("Aucun run trouvé dans l'expérience energy-forecasting.")

run_id = runs.iloc[0]["run_id"]

# 2. Recharger son modèle, sans ré-entraînement
model = mlflow.sklearn.load_model(f"runs:/{run_id}/model")

print("Modele recharge :", type(model).__name__)
print("Nombre de variables attendues :", model.n_features_in_)

# 3. Un jour d'été à prédire
# type_jour : 0 = ouvré, 1 = samedi, 2 = dimanche
jour = pd.DataFrame([{
    "temperature_prevue": 32.0,
    "type_jour": 0,
    "occupation_prevue": 80,
    "mois": 7,
    "conso_veille": 450.0,
}])

# 4. Garder les colonnes connues du modèle, dans le bon ordre
jour = jour[list(model.feature_names_in_)]

# 5. Effectuer la prédiction
prediction = model.predict(jour)[0]

print(f"Consommation prevue : {prediction:.1f} kWh")
