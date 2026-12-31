from typing import Literal
import os
import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="API Consommation d'energie")

# Configuration lue dans les variables d'environnement
TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
MODEL_URI = os.getenv("MODEL_URI", "models:/energy-model@champion")

# Le modèle est chargé une seule fois, au démarrage
mlflow.set_tracking_uri(TRACKING_URI)
model = mlflow.sklearn.load_model(MODEL_URI)
print(f"Modele charge depuis : {MODEL_URI}")

TYPES_JOUR = {"Ouvre": 0, "Samedi": 1, "Dimanche": 2}


# Données attendues, validées automatiquement
class Jour(BaseModel):
    temperature_prevue: float = Field(ge=-10, le=55)
    type_jour: Literal["Ouvre", "Samedi", "Dimanche"]
    occupation_prevue: int = Field(ge=0, le=100)
    mois: int = Field(ge=1, le=12)
    conso_veille: float = Field(ge=0)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(jour: Jour):
    ligne = pd.DataFrame([jour.model_dump()])
    ligne["type_jour"] = ligne["type_jour"].map(TYPES_JOUR)
    # garder les colonnes du modèle, dans le bon ordre
    ligne = ligne[list(model.feature_names_in_)]
    return {"consommation_kwh": round(float(model.predict(ligne)[0]), 1)}