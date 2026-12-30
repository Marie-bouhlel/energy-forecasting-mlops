import requests

URL = "http://localhost:8000"

print("GET /health ->", requests.get(URL + "/health").json())

# 1. Un jour ouvré d'été
ete = {"temperature_prevue": 32, "type_jour": "Ouvre", "occupation_prevue": 80,
       "mois": 7, "conso_veille": 450}
r = requests.post(URL + "/predict", json=ete)
print("POST /predict (ete) ->", r.status_code, r.json())

# 2. Un dimanche doux de printemps
dimanche = {"temperature_prevue": 19, "type_jour": "Dimanche", "occupation_prevue": 15,
            "mois": 4, "conso_veille": 280}
r = requests.post(URL + "/predict", json=dimanche)
print("POST /predict (dimanche) ->", r.status_code, r.json())

# 3. Erreur volontaire : la température est du texte
r = requests.post(URL + "/predict", json=dict(ete, temperature_prevue="abc"))
print("POST /predict (temperature='abc') ->", r.status_code)
print("Message :", r.json()["detail"][0]["msg"])