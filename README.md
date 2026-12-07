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
| Lot 1 | Contrat de données, collecteur tolérant aux pannes, tests, notebooks de contrôle | en relecture |
| Suite | Compose, EDA, baselines, mlforecast, MLflow, API, monitoring | à venir |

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
    │   │   └── storage.py       <- écritures atomiques, Parquet, état
    │   ├── features
    │   │   └── build_features.py  <- état à t et cible à t + 20 min (archive et collecte)
    │   ├── models
    │   │   ├── baselines.py     <- persistance et moyenne historique
    │   │   ├── evaluate.py      <- métriques (erreur moyenne, rappel et précision sur l'indisponibilité)
    │   │   ├── forecast.py      <- modèle mlforecast (régression linéaire, LightGBM ; cible nombre ou variation)
    │   │   └── train_model.py   <- entraînement et évaluation suivis par MLflow (lit params.yaml)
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

Stockage DVC : pour l'instant un dossier local propre à chaque poste, configuré hors Git (remplacer le chemin) :

```powershell
dvc remote add --local -d stockage_local C:/chemin/vers/dvc_store
dvc push
```

Un stockage partagé par l'équipe (service en ligne) reste à décider ensemble.

## Entraînement suivi par MLflow

```powershell
python -m src.models.train_model                      # tous les modèles de params.yaml
python -m src.models.train_model --only persistance   # un seul modèle
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # interface sur http://127.0.0.1:5000
```

Tout reste en local (`mlflow.db` et `mlruns/`, hors Git). Nécessite l'archive du notebook 2.0 et `references/stations_mvp.csv`.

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
- Aucune donnée n'est versionnée dans Git. Le versionnement des jeux figés (DVC) viendra plus tard.

<p><small>Organisation inspirée du <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>.</small></p>
