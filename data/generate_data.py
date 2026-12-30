import pandas as pd  # construire et manipuler le tableau de données
import numpy as np   # générer des valeurs aléatoires
from pathlib import Path

# Graine fixe : les mêmes données sont recréées à chaque exécution (reproductibilité).
np.random.seed(42)

n = 500  # nombre de jours fictifs (un bâtiment, un jour par ligne)

# Les jours se suivent : c'est une série temporelle.
dates = pd.date_range("2025-01-01", periods=n, freq="D")

# Température : cycle annuel (chaud en été, froid en hiver) + aléa.
temperature = 19.5 + 7.5 * np.cos(2 * np.pi * (dates.dayofyear - 215) / 365) + np.random.normal(0, 2.5, n)
temperature = np.round(np.asarray(temperature), 1)

# Type de jour, déduit du calendrier.
type_jour = np.select([dates.dayofweek == 5, dates.dayofweek == 6], ["Samedi", "Dimanche"], "Ouvre")

# Occupation prévue du bâtiment (%), plus faible le week-end.
occupation = np.where(type_jour == "Ouvre", np.random.randint(60, 100, n), np.random.randint(5, 40, n))

# Consommation réelle (kWh) : base + occupation + chauffage + climatisation + bruit.
consommation = (
    200
    + 2.0 * occupation
    + 9.0 * np.maximum(0, 18 - temperature)   # chauffage
    + 14.0 * np.maximum(0, temperature - 22)  # climatisation
    + np.random.normal(0, 20, n)              # ce que le modèle ne peut pas deviner
).round(1)

data = pd.DataFrame({
    "date": dates,
    # FEATURES : tout est connu la veille du jour à prédire.
    "temperature_prevue": temperature,
    "type_jour": type_jour,
    "occupation_prevue": occupation,
    "mois": dates.month,
    "conso_veille": pd.Series(consommation).shift(1),
    # TARGET (colonne à prédire)
    "consommation_kwh": consommation,
})

# Le premier jour n'a pas de veille : on lui donne sa propre valeur.
data.loc[0, "conso_veille"] = data.loc[0, "consommation_kwh"]

# Sauvegarde en CSV (non versionné à ce stade).
data.to_csv(Path(__file__).parent / "energy_data.csv", index=False)

# Affichages de contrôle.
print(data.head())
print(f"Consommation moyenne : {data['consommation_kwh'].mean():.1f} kWh")
