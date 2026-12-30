# TP3 : Suivi des expériences avec MLflow

## 1. Quel est le meilleur modèle ? Peut-on le prouver ?

| Run | n_estimators | max_depth | Variables | MAE (kWh) | RMSE (kWh) | R² |
|---|---:|---:|---:|---:|---:|---:|
| essai-1 | 100 | 5 | 5 | 17.444470 | 22.0 | 0.885673 |
| essai-2 | 50 | 3 | 5 | 24.292444 | 31.7 | 0.762835 |
| essai-3 | 100 | 5 | 4 (sans mois) | 17.323786 | 21.9 | 0.886835 |

Nous retenons *essai-3* comme meilleur modèle. Notre critère principal est la MAE, car elle s'exprime directement en kWh et indique l'erreur moyenne de prévision. Avec une MAE de **17.323786 kWh**, essai-3 obtient le meilleur résultat parmi les trois essais.

Il présente également le meilleur R² (0.886835), ce qui confirme sa bonne capacité à expliquer les variations de consommation. MLflow conserve les paramètres et les métriques de chaque run, ce qui permet de comparer les expériences et de justifier notre choix.

L'écart entre essai-1 et essai-3 reste faible (environ 0.12 kWh). Nous préférons donc essai-3, car il utilise seulement 4 variables au lieu de 5, avec des performances légèrement meilleures. Une limite reste à noter : l'évaluation porte sur une seule période de 100 jours, et ce même jeu de test a servi à choisir le modèle.

## 2. Peut-on retrouver exactement un modèle précédent ?

Oui. Chaque run conserve son propre modèle, qui n'est pas écrasé par les entraînements suivants.

Nous avons identifié le meilleur run avec le script `training/lire_runs.py` :

- Nom du run : `essai-3`
- Identifiant : `acb366eb...`
- Nombre de variables attendues : 4
- Type du modèle : `RandomForestRegressor`

Nous avons ensuite rechargé le modèle sans réentraînement avec :

```python
mlflow.sklearn.load_model(f"runs:/{run_id}/model")
```

Le résultat obtenu confirme que le modèle a bien été récupéré :

```text
Modele recharge : RandomForestRegressor
Nombre de variables attendues : 4
Consommation prevue : 456.5 kWh
```

Cela suppose d'avoir accès à `mlflow.db` et au dossier `mlruns/`, qui contiennent les informations de suivi et les modèles enregistrés localement.

## 3. Un camarade peut-il reproduire notre travail ?

En grande partie. Il doit cloner le dépôt GitHub, créer un environnement virtuel avec Python 3.11, installer les dépendances de `requirements.txt`, puis lancer :

```bash
python training/train_mlflow.py
```

Les données sont versionnées avec Git, les principales bibliothèques ont une version fixée et `random_state=42` permet de rendre l'entraînement reproductible.

Il obtiendra ses propres runs, avec des identifiants différents, car `mlflow.db` et `mlruns/` ne sont pas versionnés. L'environnement (système d'exploitation, version de Python et dépendances) peut également différer. Docker permettra de mieux maîtriser cet environnement.

## 4. Suivi automatique des expériences avec MLflow Autolog

Nous avons également exécuté le script `training/train_autolog.py` pour tester le suivi automatique des expériences avec MLflow Autolog.

Le résultat obtenu est :

```text
score test (R2) : 0.87
```

MLflow Autolog permet d'enregistrer automatiquement les paramètres, les métriques et le modèle entraîné sans devoir effectuer manuellement chaque opération de suivi.

Un avertissement a été affiché concernant les colonnes entières susceptibles de contenir des valeurs manquantes. MLflow recommande de convertir ces colonnes en `float64` lorsque cela est nécessaire afin d'éviter des problèmes de compatibilité lors de la prédiction.

**Remarque :** les avertissements affichés concernant `pip` et la sérialisation `pickle` ne signifient pas que l'entraînement a échoué. Les trois expériences ainsi que le rechargement du meilleur modèle ont bien été exécutés.
## TP4 : registry et API

*Comment désigner le modèle à utiliser ?* Avec l'alias champion :
models:/energy-model@champion désigne la version retenue, et on peut le déplacer
vers une autre version sans modifier le code.

*Comment une application utilise-t-elle le modèle ?* Elle envoie une requête
POST /predict au format JSON et reçoit la consommation prévue en kWh. Les données
invalides sont refusées avec le code 422.

*Que se passe-t-il quand on change de champion ?* On déplace l'alias puis on
redémarre l'API. Les applications clientes ne changent pas, tant que les champs
envoyés restent les mêmes.