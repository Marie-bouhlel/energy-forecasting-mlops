import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Données (à lancer depuis la racine du projet)
df = pd.read_csv("data/energy_data.csv")
df["type_jour"] = df["type_jour"].map({"Ouvre": 0, "Samedi": 1, "Dimanche": 2})
y = df["consommation_kwh"]

TOUT = ["temperature_prevue", "type_jour", "occupation_prevue", "mois", "conso_veille"]
SANS_MOIS = ["temperature_prevue", "type_jour", "occupation_prevue", "conso_veille"]


def lancer_essai(nom, n_estimators, max_depth, colonnes):
    # shuffle=False : on entraîne sur le passé et on teste sur le futur
    X_train, X_test, y_train, y_test = train_test_split(df[colonnes], y, test_size=0.2, shuffle=False)

    with mlflow.start_run(run_name=nom):
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)
        pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, pred)
        rmse = root_mean_squared_error(y_test, pred)
        r2 = r2_score(y_test, pred)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("features", ",".join(colonnes))
        mlflow.log_metric("mae", mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")

        print(f"{nom} -> mae : {mae:.1f} | rmse : {rmse:.1f} | r2 : {r2:.3f}")


mlflow.set_experiment("energy-forecasting")
lancer_essai("essai-1", 100, 5, TOUT)
lancer_essai("essai-2", 50, 3, TOUT)
lancer_essai("essai-3", 100, 5, SANS_MOIS)