Vélib' MLOps : prévision de disponibilité à 20 minutes
==============================

Projet final Machine Learning Engineering / MLOps, Liora (ex-DataScientest), promotion MLE juin 2025.
Équipe : Khoty, Sophie, Loyck Daryl. Suite du projet Data Product Management 2025.

**Question métier** : à l'instant *t*, pour une station Vélib', y aura-t-il au moins un vélo à louer,
et au moins une bornette libre pour le rendre, à *t + 20 min* ?

## État d'avancement

| Lot | Contenu | Statut |
|---|---|---|
| Phase 00 | Audit et cadrage (`references/phase_00_audit.md`) | fait |
| Lot 1 | Contrat de données, collecteur tolérant aux pannes, tests, notebooks de contrôle | fait |
| Phase 2 | EDA, choix de 15 stations, baselines, premier modèle mlforecast | fait |
| Phase 3 | Suivi MLflow, pipeline DVC | fait |
| Phase 4 | API FastAPI de prévision, intégration continue (GitHub Actions), Docker Compose | fait |
| Phase 5 | Surveillance : journal des prévisions, comparaison avec la réalité, tableau de bord Grafana, alertes ; réentraînement automatique avec registre de modèles MLflow | en cours |

## Organisation du projet

Le dépôt suit le gabarit fourni par l'école (cookiecutter data science).

    ├── README.md
    ├── requirements.txt       <- dépendances (installées par la CI)
    ├── environment.yml        <- environnement Anaconda (Python 3.10, comme la CI)
    ├── pytest.ini, .flake8    <- configuration des tests et du lint
    ├── params.yaml            <- paramètres de l'entraînement (données, découpage, modèles)
    ├── dvc.yaml, dvc.lock     <- pipeline DVC (téléchargement, entraînement, évaluation) et son état
    ├── .dvc/                  <- configuration DVC (le cache et la configuration locale restent hors Git)
    ├── mlflow.db, mlruns      <- suivi MLflow local, hors Git (créés au premier entraînement)
    ├── .env.example           <- paramètres du collecteur (aucun secret nécessaire)
    ├── data                   <- hors Git
    │   ├── external           <- sources tierces
    │   ├── interim            <- relevés validés, un Parquet par relevé
    │   ├── processed          <- jeux finaux de modélisation
    │   └── raw                <- réponses brutes de l'API (JSON gzip)
    ├── models                 <- modèles entraînés
    ├── notebooks
    │   ├── 1.0-kw-decouverte-flux-gbfs.ipynb
    │   ├── 1.1-kw-controle-collecte.ipynb
    │   ├── 2.0-kw-profilage-historique-dispatch70.ipynb
    │   ├── 2.1-kw-exploration-choix-stations.ipynb
    │   ├── 2.2-kw-baselines.ipynb
    │   ├── 2.3-kw-premier-modele-mlforecast.ipynb
    │   └── 3.0-kw-suivi-experiences-mlflow.ipynb
    ├── references
    │   ├── data_contract.md   <- contrat de données (schéma, clés, règles)
    │   ├── decision_log.md    <- journal des décisions
    │   ├── stations_mvp.csv   <- 15 stations proposées pour le premier modèle (notebook 2.1)
    │   └── phase_00_audit.md  <- audit initial
    ├── reports
    │   ├── baselines_2.2.csv  <- scores des baselines (notebook 2.2), référence pour les modèles
    │   ├── mlforecast_2.3.csv <- scores du premier modèle mlforecast (notebook 2.3)
    │   └── metrics.json       <- métriques du dernier dvc repro (suivies par DVC)
    ├── src
    │   ├── settings.py        <- paramètres (variables d'environnement, .env)
    │   ├── logging_utils.py   <- logs structurés JSON
    │   ├── data
    │   │   ├── make_dataset.py  <- point d'entrée de la collecte
    │   │   ├── download_archive.py <- téléchargement vérifié de l'archive DisPatch70 (étape DVC)
    │   │   ├── collector.py     <- boucle de collecte idempotente
    │   │   ├── client.py        <- HTTP : timeout, retries bornés, backoff, 429
    │   │   ├── schemas.py       <- validation Pydantic et normalisation
    │   │   ├── storage.py       <- écritures atomiques, Parquet, état
    │   │   └── recent.py        <- lecture des relevés récents de la collecte pour l'API
    │   ├── features
    │   │   └── build_features.py  <- état à t et cible à t + 20 min (archive et collecte)
    │   ├── models
    │   │   ├── baselines.py     <- persistance et moyenne historique
    │   │   ├── evaluate.py      <- métriques (erreur moyenne, rappel et précision sur l'indisponibilité)
    │   │   ├── forecast.py      <- modèle mlforecast (régression linéaire, LightGBM ; cible nombre ou variation)
    │   │   ├── train_model.py   <- entraînement et évaluation suivis par MLflow (lit params.yaml)
    │   │   ├── predict_model.py <- prévision en direct avec le modèle relu depuis MLflow
    │   │   └── retrain.py       <- réentraînement automatique, comparaison et promotion dans le registre MLflow
    │   ├── monitoring
    │   │   ├── forecast_log.py  <- journal des prévisions (toutes les 10 min)
    │   │   ├── match.py         <- comparaison prévision / réalité, scores
    │   │   └── metrics.py       <- indicateurs Prometheus (/metrics de l'API)
    │   ├── api
    │   │   └── main.py          <- API FastAPI (/health, /stations, /predict)
    │   └── visualization
    └── tests
        ├── fixtures           <- extraits réels étiquetés et cas synthétiques
        ├── unit               <- tests sans réseau
        └── integration        <- test sur la vraie API (pytest -m live)

## Installation (Anaconda)

Depuis une invite **Anaconda Prompt**, à la racine du dépôt :

```powershell
conda env create -f environment.yml
conda activate velib-mlops
```

Sans Anaconda : `python -m venv .venv`, puis `.venv\Scripts\pip install -r requirements.txt`.

## Tests

```powershell
pytest                 # tests unitaires, sans réseau
pytest -m live         # test réel contre l'API Vélib'
flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics   # contrôle bloquant de la CI
```

Intégration continue (`.github/workflows/ci.yml`) : à chaque push, sur toutes les branches, et à chaque PR vers
`main`, GitHub installe `requirements.txt` sous Python 3.10 puis lance flake8 et pytest ; il vérifie ensuite que
l'image Docker se construit. Le résultat s'affiche dans l'onglet **Actions** du dépôt et sur la PR.

## Pipeline reproductible (DVC)

```powershell
dvc repro          # télécharge l'archive si besoin, entraîne et évalue ; ne refait que ce qui a changé
dvc metrics show   # affiche reports/metrics.json
dvc status         # indique si une étape doit être relancée
```

Étapes (`dvc.yaml`) : `telecharger_archive` (archive vérifiée par son empreinte SHA-256), puis `entrainer_evaluer`
(lit `params.yaml`, un run MLflow par modèle, écrit `reports/metrics.json`). Modifier un paramètre ou un fichier de
code relance automatiquement l'étape concernée. Chacun peut tout reconstruire sans recevoir de données : l'archive
est retéléchargée depuis sa source.

Stockage DVC : un dossier local propre à chaque poste, configuré hors Git (remplacer le chemin) :

```powershell
dvc remote add --local -d stockage_local C:/chemin/vers/dvc_store
dvc push
```

## Entraînement suivi par MLflow

```powershell
python -m src.models.train_model                      # tous les modèles de params.yaml
python -m src.models.train_model --only persistance   # un seul modèle
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # interface sur http://127.0.0.1:5000
```

Tout reste en local (`mlflow.db` et `mlruns/`, hors Git). Nécessite l'archive du notebook 2.0 et `references/stations_mvp.csv`.

## API de prévision (FastAPI)

```powershell
uvicorn src.api.main:app --port 8000
```

Documentation interactive : http://127.0.0.1:8000/docs. Routes :

| Route | Réponse |
|---|---|
| `GET /health` | modèle servi (nom, run MLflow, version du registre), date du dernier relevé de la collecte, `ok` ou `donnees_perimees` |
| `GET /stations` | les 15 stations servies |
| `GET /predict/{station_id}` | prévision à 20 min pour une station : vélos et bornettes prévus, disponibilité, qualité de l'historique |
| `GET /predict` | la même chose pour toutes les stations |

Paramètre `at` (facultatif, ISO 8601) : instant de la prévision, par défaut le dernier relevé de la collecte ; il permet
de rejouer une prévision passée, par exemple `/predict/6512?at=2026-12-03T17:29:00Z`.

Fonctionnement : le modèle servi est la version du modèle enregistré `velib-t20` marquée `production` dans le
registre MLflow (voir Réentraînement automatique) ; tant que rien n'est enregistré, c'est le run MLflow le plus récent
nommé `lightgbm_variation` (partie `serving` de `params.yaml`). Le modèle en production est revérifié toutes les 5 min
au plus : un changement de version est pris en compte sans redémarrer l'API. L'API lit les relevés de la collecte (`data/interim`, ou le dossier indiqué par `VELIB_DATA_DIR`),
reconstitue l'état des stations sur une grille de 10 min et prévoit l'état 20 min plus tard. Il faut au moins 70 min
de relevés sans trou de plus de 30 min (sinon réponse 503 avec l'explication) ; avec moins de 24 h 10,
`history_complete` vaut `false` : le retard de 24 h manque et la prévision est moins sûre. Avec un historique complet,
la prévision est identique à celle de l'évaluation (vérifié sur l'archive et dans les tests).

## Docker Compose

Prérequis : Docker Desktop démarré, et un modèle entraîné sur le poste (`dvc repro` remplit `mlflow.db` et `mlruns/`).

```powershell
docker compose up --build -d     # construit l'image et démarre tous les services
docker compose ps                # état des services
docker compose logs -f api       # journaux d'un service (Ctrl+C pour quitter l'affichage)
docker compose down              # arrêt
```

| Service | Rôle | Adresse |
|---|---|---|
| `collecte` | relevé du flux Vélib' toutes les 30 s, écrit dans `./data` | |
| `api` | API de prévision | http://127.0.0.1:8000/docs |
| `surveillance` | toutes les 10 min, enregistre la prévision des 15 stations dans `./data/predictions` | |
| `reentrainement` | chaque jour à 03:30 (heure de Paris), réentraînement et promotion éventuelle | |
| `mlflow` | interface MLflow (lecture seule) | http://127.0.0.1:5000 |
| `prometheus` | lit chaque minute `/metrics` de l'API, évalue les règles d'alerte | http://127.0.0.1:9090 |
| `grafana` | tableau de bord de surveillance (consultation sans compte) | http://127.0.0.1:3000 |

Une seule image (`Dockerfile`, Python 3.10) sert aux services du projet. Les données, la base MLflow et les modèles
ne sont pas dans l'image : ils restent sur le poste et sont montés dans les conteneurs (seul `reentrainement` écrit
dans la base MLflow ; l'API, la surveillance et l'interface MLflow la lisent). Pour démarrer seulement l'API et MLflow, sans collecte : `docker compose up -d api mlflow`.

## Surveillance : prévisions comparées à la réalité

```powershell
python -m src.monitoring.forecast_log --once     # enregistre une prévision (le service Docker le fait toutes les 10 min)
python -m src.monitoring.match                   # scores du modèle et de la persistance sur les prévisions vérifiables
python -m src.monitoring.match --by station      # erreur moyenne par station (ou --by hour : par heure de Paris)
```

Toutes les 10 min, la prévision à 20 min des 15 stations est enregistrée (`data/predictions`, hors Git), que l'API
soit interrogée ou non. 20 min plus tard, la collecte donne l'état réel : la prévision est notée si cet état date de
5 min au plus, sinon elle reste non vérifiable. La persistance est notée sur les mêmes lignes, comme référence.

Suivi en continu : l'API expose ces scores sur `/metrics` (format Prometheus), sur la dernière heure et les dernières
24 h, avec l'âge des données et le modèle servi. Prometheus les relève chaque minute et garde leur historique ;
Grafana les affiche (`monitoring/grafana/dashboards/velib.json`, chargé automatiquement). Règles d'alerte dans
`monitoring/alertes.yml` : API injoignable, collecte arrêtée depuis plus de 30 min, plus de prévision enregistrée
depuis 30 min, modèle nettement moins bon que la persistance sur 24 h (erreur plus de 20 % au-dessus, au moins 150
prévisions vérifiées). Tous les ports ne sont ouverts que sur le poste (127.0.0.1).

## Réentraînement automatique

```powershell
python -m src.models.retrain                      # un passage (le service Docker le fait chaque jour à 03:30)
python -m src.models.retrain --set-production 1   # retour arrière : remet la version 1 en production
```

Un passage (`src/models/retrain.py`, réglages dans la partie `retrain` de `params.yaml`) :

1. période de contrôle : les dernières 24 h de la collecte ; elle doit compter au moins 500 prévisions notables
   (état frais à t et à T, au moins 70 min de relevés sans trou avant t), sinon le passage s'arrête sans décision ;
2. candidat : même recette que le modèle servi (`lightgbm_variation`), appris sur l'archive et sur la collecte
   antérieure à la période de contrôle (chaque période de collecte sans trou est une série à part, gardée si elle
   dure au moins 24 h) ;
3. comparaison sur la période de contrôle, dans les conditions du service : candidat, modèle en production,
   persistance (la prévision du modèle en production y est identique à celle de l'API, vérifié sur la collecte) ;
4. décision : promu si son erreur moyenne (vélos + bornettes) est inférieure ou égale à celle du modèle en production.

Chaque passage qui va jusqu'à l'entraînement donne un run MLflow (expérience `velib-t20-reentrainement`) avec les
scores des trois prévisions, la décision et sa raison. Un candidat promu devient une nouvelle version du modèle
enregistré `velib-t20`, marquée `production` ; l'API et la surveillance la chargent d'elles-mêmes. Au premier passage,
le modèle servi jusque-là est enregistré comme version 1. Toutes les versions restent dans le registre.

## Collecte des données

```powershell
python -m src.data.make_dataset --once              # un relevé pour vérifier
python -m src.data.make_dataset --duration-s 1800   # 30 minutes
python -m src.data.make_dataset                     # en continu (Ctrl+C pour arrêter proprement)
```

Les données arrivent dans `data/` (structure détaillée dans `references/data_contract.md`, partie 7).
Relancer la collecte après un arrêt ne crée pas de doublon. Les minutes non collectées sont perdues
définitivement : la collecte doit tourner sur une machine allumée en permanence.

## Notebooks

Lancer `jupyter notebook` depuis la racine du dépôt, puis exécuter dans l'ordre :

1. `1.0-kw-decouverte-flux-gbfs.ipynb` : interroge une fois l'API, décrit le schéma et la qualité d'un relevé.
2. `1.1-kw-controle-collecte.ipynb` : contrôle ce que la collecte a écrit (trous, erreurs, volume).
3. `2.0-kw-profilage-historique-dispatch70.ipynb` : profil d'un mois d'historique externe (archive DisPatch70, septembre 2025). Le fichier se télécharge depuis le notebook (`DOWNLOAD = True`).
4. `2.1-kw-exploration-choix-stations.ipynb` : reconstitue l'état des stations sur septembre 2025, mesure le temps passé vide ou pleine, décrit les rythmes horaires et propose 15 stations (`references/stations_mvp.csv`). Nécessite l'archive du notebook 2.0.
5. `2.2-kw-baselines.ipynb` : évalue la persistance et la moyenne historique à t + 20 min sur les 15 stations (apprentissage du 1er au 21 septembre 2025, test du 22 au 30), puis sur notre collecte ; scores dans `reports/baselines_2.2.csv`.
6. `2.3-kw-premier-modele-mlforecast.ipynb` : premier modèle mlforecast (grille de 10 min, régression linéaire et LightGBM) comparé aux baselines sur le même découpage ; scores dans `reports/mlforecast_2.3.csv`.
7. `3.0-kw-suivi-experiences-mlflow.ipynb` : lance les entraînements de `params.yaml` (un run MLflow par modèle), dont la cible "variation", puis relit et compare les runs dans MLflow.

## Données

- Source : flux GBFS Vélib' Métropole, sans clé, Licence Ouverte (mention de la source obligatoire).
- Aucune donnée n'est versionnée dans Git. L'archive historique est décrite et vérifiée par DVC (`dvc.yaml`, `dvc.lock`) ;
  les relevés de la collecte restent sur le poste qui collecte.

<p><small>Organisation inspirée du <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>.</small></p>
