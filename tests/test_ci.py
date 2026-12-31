import os

# app.py lit MODEL_URI au moment de l'import
os.environ["MODEL_URI"] = "api/model"

from fastapi.testclient import TestClient

from api.app import app

client = TestClient(app)

JOUR_ETE = {"temperature_prevue": 32, "type_jour": "Ouvre", "occupation_prevue": 80,
            "mois": 7, "conso_veille": 450}


def predire(jour):
    reponse = client.post("/predict", json=jour)
    assert reponse.status_code == 200
    return reponse.json()["consommation_kwh"]


def test_health():
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {"status": "ok"}


def test_prediction_ete_plausible():
    assert 400 < predire(JOUR_ETE) < 520


def test_dimanche_consomme_moins():
    dimanche = dict(JOUR_ETE, temperature_prevue=19, type_jour="Dimanche",
                    occupation_prevue=15, mois=4, conso_veille=280)
    assert predire(dimanche) < predire(JOUR_ETE)


def test_donnee_invalide_refusee():
    reponse = client.post("/predict", json=dict(JOUR_ETE, temperature_prevue="abc"))
    assert reponse.status_code == 422