from typing import Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="API Consommation d'energie")

# Le champion est chargé une seule fois, au démarrage
mlflow.set_tracking_uri("sqlite:///mlflow.db")
model = mlflow.sklearn.load_model("models:/energy-model@champion")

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