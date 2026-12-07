# PHASE 00 : Audit et cadrage

Date : 03/12/2026. Auteur : Khoty. Légende : **[C]** constaté ; **[H]** hypothèse ; **[P]** proposition.

## 1. État initial

- **[C]** Dossier de travail : 4 documents sources (sujet officiel, CR du 30/11, présentation DPM, kick-off Liora) et le brief technique. Aucun code, aucun dépôt Git local.
- **[C]** Python 3.11 disponible ; Docker et Podman absents du poste ; WSL2 (Ubuntu) installé.
- **[C]** Une invitation au dépôt école `DataScientest-Studio/jun25_alt2_mle_mlops_dispo_velo` (envoyée le 17/11/2026) avait expiré au 03/12/2026 ; renvoi demandé au référent.
- **[C]** Aucune collecte Vélib' active identifiée.
- **[C]** Les identifiants GitHub de Sophie notés dans le CR (`sophied78`, `sophiedes78`) n'existent pas sur GitHub : à confirmer avec elle.

## 2. Exigences et décisions

| Thème | Sujet officiel | CR du 30/11 | Remarque |
|---|---|---|---|
| Question | Vélo / bornette disponible à t+20 min | | Le DPM visait 15/30/60 min |
| Priorité | Chaîne de production > performance | Niveau 1, sous-ensemble de stations | Cohérent |
| Niveau 1 | Collecteur idempotent et tolérant aux pannes ; baselines persistance et moyenne historique ; évaluation sur changements réels | Collecteur : Daryl & Sophie (S50) | |
| Modèle | mlforecast suggéré | mlforecast validé | |
| Environnement | | Docker/Podman Compose (S49) | Docker absent du poste de Khoty |
| Échéances | Soutenance obligatoire | 22/12 19 h (EDA + benchmark) ; 11/01/2027 (revue Vincent) | Dates de soutenance non fournies |

Les chiffres du DPM (87,5 %, MAE 2,1 vélos, etc.) sont des objectifs illustratifs, pas des résultats.

## 3. Flux Vélib' (requêtes en lecture seule le 03/12/2026)

- **[C]** `gbfs.json`, `system_information.json`, `station_information.json` (285 Ko, 1 525 stations), `station_status.json` (466 Ko, 1 525 stations) : HTTP 200, sans clé.
- **[C]** Format non standard : `lastUpdatedOther` au lieu de `last_updated`, pas de version, `ttl` = 3600.
- **[C]** Rafraîchissement environ chaque minute (61-122 s mesurés) ; 164 à 300 stations changent de stock entre deux relevés.
- **[C]** `last_reported` peu fiable (âge médian ~21 min, mis à jour par lots).
- **[C]** Sur un relevé : 4 stations non installées, 24 sans location/retour, 164 sans vélo, 66 sans bornette, 15 avec vélos + bornettes > capacité.
- **[C]** Pas d'historique officiel publié par Vélib'. Archive communautaire `lovasoa/historique-velib-opendata` inactive depuis 04/2023.
- **[H]** Pistes à vérifier : MaxHalford/bike-sharing-history, Hugging Face DisPatch70, data.citybik.es.

## 4. Risques

| # | Risque | Gravité | Réponse |
|---|---|---|---|
| R1 | Collecte non démarrée -> perte définitive d'historique | Critique | Collecteur minimal au plus tôt |
| R2 | Collecte sur PC personnel | Élevée | Hôte permanent + mesure des trous |
| R3 | Dépôts parallèles / attribution floue | Élevée | Dépôt école + répartition écrite |
| R4 | Flux non standard | Moyenne | Contrat de données + tests sur réponses réelles |
| R5 | Docker absent | Moyenne | Installation après accord |
| R6 | Historique court au 22/12 | Moyenne | Rapport honnête des limites |

## 5. Architecture minimale retenue pour la phase 1

Flux GBFS -> collecteur Python (httpx, retries bornés) -> JSON brut gzip + Parquet par snapshot -> validation Pydantic -> (phases suivantes) features -> baselines -> mlforecast -> MLflow -> FastAPI.

Voir `data_contract.md` et `decision_log.md`.
