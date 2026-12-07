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
    │   └── 2.0-kw-profilage-historique-dispatch70.ipynb
    ├── references
    │   ├── data_contract.md   <- contrat de données (schéma, clés, règles)
    │   ├── decision_log.md    <- journal des décisions
    │   └── phase_00_audit.md  <- audit initial
    ├── reports
    ├── src
    │   ├── settings.py        <- paramètres (variables d'environnement, .env)
    │   ├── logging_utils.py   <- logs structurés JSON
    │   ├── data
    │   │   ├── make_dataset.py  <- point d'entrée de la collecte
    │   │   ├── collector.py     <- boucle de collecte idempotente
    │   │   ├── client.py        <- HTTP : timeout, retries bornés, backoff, 429
    │   │   ├── schemas.py       <- validation Pydantic et normalisation
    │   │   └── storage.py       <- écritures atomiques, Parquet, état
    │   ├── features
    │   ├── models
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

## Données

- Source : flux GBFS Vélib' Métropole, sans clé, Licence Ouverte (mention de la source obligatoire).
- Aucune donnée n'est versionnée dans Git. Le versionnement des jeux figés (DVC) viendra plus tard.

<p><small>Organisation inspirée du <a target="_blank" href="https://drivendata.github.io/cookiecutter-data-science/">cookiecutter data science project template</a>.</small></p>
