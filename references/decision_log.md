# Journal des décisions

Chaque entrée indique : date, décision, origine, statut (**actée** = validée par l'équipe, **proposée** = en attente).

| # | Date | Décision | Origine | Statut |
|---|---|---|---|---|
| D01 | 30/11/2026 | Source : flux temps réel Vélib' Métropole (JSON GBFS), référencé sur transport.data.gouv.fr | CR du 30/11 | actée |
| D02 | 30/11/2026 | Collecteur robuste et tolérant aux pannes | CR du 30/11 | actée |
| D03 | 30/11/2026 | Environnement reproductible Docker ou Podman Compose | CR du 30/11 | actée |
| D04 | 30/11/2026 | Niveau 1 sur un sous-ensemble de stations ; suite Nixtla mlforecast | CR du 30/11 | actée |
| D05 | 30/11/2026 | Dépôt partagé, `main` protégée, branches individuelles | CR du 30/11 | actée |
| D06 | 03/12/2026 | Utiliser le dépôt école `DataScientest-Studio/jun25_alt2_mle_mlops_dispo_velo` plutôt qu'en créer un nouveau (invitation expirée, renvoi demandé au référent) | Khoty | proposée à l'équipe |
| D07 | 03/12/2026 | Instant d'observation = `lastUpdatedOther` ; `last_reported` informatif seulement | Audit du flux (data_contract §1.1) | proposée |
| D08 | 03/12/2026 | Clé ligne = (`station_id`, `source_last_updated_utc`) ; pas de dédoublonnage sur les valeurs | data_contract §3 | proposée |
| D09 | 03/12/2026 | Stockage niveau 1 : JSON brut gzip + Parquet par snapshot partitionné par date ; pas de base SQL au départ | data_contract §7 | proposée |
| D10 | 03/12/2026 | Collecte de tout le réseau (1 525 stations), entraînement MVP sur 10-20 stations à choisir | Brief §5 | proposée |
| D11 | 03/12/2026 | Relevé toutes les 30 s (au lieu de 60 s) pour ne plus manquer de publication ; les doublons ne sont pas stockés | Constat sur la collecte réelle, choix de Khoty | appliquée, à confirmer en équipe |
| D12 | 03/12/2026 | Code et identifiants en anglais, documentation en français | Brief §11 | proposée |
| D13 | 03/12/2026 | Code du lot 1 intégré au gabarit de l'école : collecte dans `src/data/` (point d'entrée `make_dataset.py`), documentation dans `references/`, couche `interim` pour les relevés validés | Inspection du dépôt | proposée |
| D14 | 03/12/2026 | Compatibilité Python 3.10 (version de la CI du dépôt) ; environnement Anaconda en 3.10 | CI `python-app.yml` | proposée |
| D15 | 03/12/2026 | Historique externe : archive Hugging Face `hulnegy/DisPatch70` (Paris), un mois téléchargé (09/2025) dans `data/external/`, hors Git. Sans licence déclarée : exploration interne seulement, pas de redistribution | Notebook 2.0 | proposée, licence à valider avec le mentor |
| D16 | 03/12/2026 | L'archive est un journal de changements (une ligne quand le stock change) : l'état est reconstitué par report en avant, seulement si l'archive relevait le flux moins de 30 min avant ; les 5 identifiants présents à deux positions au même instant sont exclus | Notebook 2.0 | proposée |
| D17 | 03/12/2026 | Archive utilisée pour l'EDA, le choix des stations et la baseline moyenne historique ; l'évaluation à 20 min se fait sur notre collecte (cadence de l'archive irrégulière, environ 16 min en médiane) | Notebook 2.0 | proposée |
| D18 | 07/12/2026 | Travail d'équipe dans `Daryl01/mle_mlops_velib` (branche par personne, fusion dans `main` après accord), puis report vers le dépôt de l'école pour le mentor | Création du dépôt par Loyck Daryl le 06/12 | proposée |
