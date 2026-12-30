
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/energy_data.csv")
df["type_jour"] = df["type_jour"].map({"Ouvre": 0, "Samedi": 1, "Dimanche": 2})
X = df[["temperature_prevue", "type_jour", "occupation_prevue", "mois", "conso_veille"]]
X_train, X_test, y_train, y_test = train_test_split(X, df["consommation_kwh"], test_size=0.2, shuffle=False)

mlflow.set_experiment("energy-forecasting")
mlflow.sklearn.autolog(serialization_format="cloudpickle")

with mlflow.start_run(run_name="essai-auto"):
    model = RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42)
    model.fit(X_train, y_train)
    print("score test (R2) :", round(model.score(X_test, y_test), 3))