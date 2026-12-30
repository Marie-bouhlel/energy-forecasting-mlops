import mlflow

# Trié par MAE croissante : la plus petite erreur en premier
runs = mlflow.search_runs(experiment_names=["energy-forecasting"], order_by=["metrics.mae ASC"])

colonnes = ["tags.mlflow.runName", "params.n_estimators", "params.max_depth", "metrics.mae", "metrics.r2"]
print(runs[colonnes].to_string(index=False))

meilleur = runs.iloc[0]
print()
print("Meilleur run :", meilleur["tags.mlflow.runName"], "| id :", meilleur["run_id"][:8], "...")