# Contrat de données : Collecte Vélib' Métropole

Version 0.1, 03/12/2026, **proposition à valider par l'équipe** (Khoty, Sophie, Loyck Daryl).

Légende : **[C]** constaté sur le flux réel le 03/12/2026 (~11 h 20 UTC) ; **[D]** décision proposée par ce contrat.

---

## 1. Source

| Élément | Valeur |
|---|---|
| Fournisseur | Vélib' Métropole (opérateur Smovengo) |
| Base URL | `https://velib-metropole-opendata.smovengo.cloud/opendata/Velib_Metropole` |
| Flux utilisés | `station_status.json` (état dynamique), `station_information.json` (référentiel stations) |
| Authentification | Aucune clé **[C]** |
| Licence | Licence Ouverte / Etalab (d'après le sujet officiel), mention de la source obligatoire |
| Fuseau déclaré | `Europe/Paris` (`system_information.json`) **[C]** |

### 1.1 Particularités constatées du flux **[C]**

1. **Pas de champ `version`** et pas de `last_updated` standard GBFS : l'horodatage de publication s'appelle `lastUpdatedOther` (epoch secondes UTC).
2. `ttl` vaut **3600** alors que le flux est rafraîchi **environ chaque minute** : on ne se fie pas au `ttl` pour la cadence.
3. Rafraîchissement mesuré : `lastUpdatedOther` = 11:18:41, 11:20:43, 11:21:50, 11:22:51 (relevés espacés de ~75 s) -> intervalles de 61 à 122 s. Entre deux relevés, 164 à 300 stations ont changé de stock.
4. **`last_reported` n'est pas un indicateur de fraîcheur par station** : âge médian ~21 min, mis à jour par lots (une seule fois sur 4 relevés), quelques valeurs vieilles de plusieurs années.
5. Champs dupliqués camelCase / snake_case (`numBikesAvailable` / `num_bikes_available`, etc.). On lit uniquement la forme snake_case.
6. `num_bikes_available_types` est une **liste de dictionnaires à une clé** : `[{"mechanical": 3}, {"ebike": 4}]`.
7. `station_id` est un **entier** dans le JSON ; `stationCode` est une chaîne (ex. `"16107"`).
8. Indicateurs `is_installed`, `is_renting`, `is_returning` codés `0/1`.
9. 1 525 stations dans les deux flux, mêmes identifiants (relevé du 03/12/2026).
10. 15 stations sur 1 525 avaient `vélos + bornettes libres > capacité` sur un relevé.

## 2. Définition des instants **[D]**

| Nom | Origine | Rôle |
|---|---|---|
| `source_last_updated_utc` | `lastUpdatedOther` du flux | **Instant d'observation officiel** du relevé (clé) |
| `collected_at_utc` | horloge du collecteur au moment de la réponse HTTP | Mesure de latence et diagnostic |
| `last_reported_utc` | `last_reported` par station | Information seulement, **jamais** utilisée comme instant d'observation |

Tous les instants sont stockés en **UTC**. L'heure locale `Europe/Paris` (calendrier, changement d'heure) est dérivée plus tard, dans les features.

## 3. Clé et idempotence **[D]**

- Un relevé (snapshot) est identifié par `source_last_updated_utc`.
- Une ligne est identifiée par **(`station_id`, `source_last_updated_utc`)**.
- Si un snapshot déjà stocké est relu (même `lastUpdatedOther`), il **n'est pas réécrit** (événement `snapshot_already_stored`). Un redémarrage du collecteur ne crée donc pas de doublon.
- On ne déduplique **jamais** sur la valeur des stocks : un stock inchangé entre deux minutes est une observation légitime.
- Un snapshot dont `lastUpdatedOther` est **plus ancien** que le dernier stocké est conservé (clé différente) mais signalé (`snapshot_out_of_order`).
- Les minutes manquées (panne, PC éteint) sont **perdues** : elles ne sont ni reconstruites ni interpolées.

## 4. Schéma de la couche interim `station_status` **[D]**

Fichier Parquet, un fichier par snapshot :
`data/interim/station_status/date=YYYY-MM-DD/station_status_<lastUpdatedOther>.parquet`
(la date de partition est celle de `source_last_updated_utc` en UTC).

| Colonne | Type Arrow | Nullable | Origine / règle |
|---|---|---|---|
| `station_id` | string | non | `station_id` converti en texte |
| `station_code` | string | oui | `stationCode` |
| `source_last_updated_utc` | timestamp[ms, UTC] | non | `lastUpdatedOther` |
| `collected_at_utc` | timestamp[ms, UTC] | non | horloge collecteur |
| `last_reported_utc` | timestamp[ms, UTC] | oui | `last_reported` |
| `num_bikes_available` | int16 | non | `num_bikes_available` |
| `num_bikes_mechanical` | int16 | oui | clé `mechanical` de `num_bikes_available_types` |
| `num_bikes_ebike` | int16 | oui | clé `ebike` de `num_bikes_available_types` |
| `num_docks_available` | int16 | non | `num_docks_available` |
| `is_installed` | bool | non | `is_installed` (0/1) |
| `is_renting` | bool | non | `is_renting` (0/1) |
| `is_returning` | bool | non | `is_returning` (0/1) |
| `schema_version` | string | non | version de ce contrat (`"0.1"`) |
| `source` | string | non | `"velib_metropole_gbfs"` |

## 5. Schéma de la couche interim `station_information` **[D]**

Un fichier **uniquement quand le contenu change** (comparaison d'empreinte SHA-256 des stations triées) :
`data/interim/station_information/station_information_<lastUpdatedOther>.parquet`

| Colonne | Type | Nullable |
|---|---|---|
| `station_id` | string | non |
| `station_code` | string | oui |
| `name` | string | non |
| `lat`, `lon` | float64 | non |
| `capacity` | int16 | oui |
| `valid_from_utc` | timestamp[ms, UTC] | non (= `lastUpdatedOther` du fichier) |
| `collected_at_utc` | timestamp[ms, UTC] | non |
| `schema_version`, `source` | string | non |

La validité d'une version court de `valid_from_utc` jusqu'au `valid_from_utc` du fichier suivant.

## 6. Règles de validation **[D]**

Rejet de la **ligne** (écrite dans le journal d'erreurs, jamais supprimée silencieusement) si :
- `station_id` absent ;
- `num_bikes_available` ou `num_docks_available` absent, non entier ou négatif ;
- indicateurs `is_*` absents ou hors {0, 1, true, false}.

Rejet du **snapshot entier** si : réponse non-JSON, `lastUpdatedOther` absent, ou `data.stations` absent.

**Non bloquant, signalé, pas corrigé** (contrôles de qualité faits en aval, notebooks puis module `validation`) :
- `mechanical + ebike != num_bikes_available` ;
- `vélos + bornettes > capacity` ;
- `last_reported` très ancien ;
- station présente dans un flux et absente de l'autre.

**Aucune imputation.** Une donnée absente reste absente ; les labels manquants seront exclus de l'évaluation.

## 7. Couches de stockage **[D]**

```
data/
  raw/station_status/date=YYYY-MM-DD/station_status_<ts>.json.gz       # réponse brute (si VELIB_KEEP_RAW=true)
  raw/station_information/date=YYYY-MM-DD/station_information_<ts>.json.gz
  interim/station_status/date=YYYY-MM-DD/station_status_<ts>.parquet
  interim/station_information/station_information_<ts>.parquet
  errors/date=YYYY-MM-DD/errors.jsonl                                  # erreurs HTTP, JSON, lignes rejetées
  errors/date=YYYY-MM-DD/invalid_<collected_ts>.bin                     # corps non-JSON conservé
  logs/collector-YYYY-MM-DD.jsonl                                       # logs structurés
  state/collector_state.json                                            # dernier succès, compteurs
```

Toutes les écritures sont **atomiques** (fichier temporaire puis renommage). Le dossier `data/` est exclu de Git.

Correspondance avec le gabarit du dépôt : `data/raw` reçoit les réponses brutes, `data/interim` les tables validées par relevé. `data/processed` est réservé aux jeux finaux de modélisation (phase 2) et `data/external` aux sources tierces (archive Hugging Face, météo).

## 8. Volumétrie estimée (à mesurer en réel)

- Réponse brute `station_status` : ~466 Ko **[C]**. À 1 relevé/min : ~670 Mo/jour non compressé ; compression gzip à mesurer.
- ~2,2 M lignes/jour (1 525 stations x 1 440 min) en Parquet : taille à mesurer après 24 h de collecte.
- **Mesure sur 14 relevés réels** (03/12/2026, notebook 1.1) : environ 40 Ko de brut gzip et 34 Ko de Parquet par relevé, soit **environ 57 Mo/jour de bruts et 48 Mo/jour de Parquet** (environ 105 Mo/jour au total) à 1 relevé par minute. À confirmer sur 24 h.
- **Cadence observée** : le flux publie environ toutes les 60 s mais avec un léger décalage ; avec un relevé toutes les 60 s, il arrive de relire la même publication (`already_stored`) puis d'en manquer une. Deux publications espacées de 2 s ont aussi été vues (15:20:35 et 15:20:37 UTC). Cette observation a motivé le passage à 30 s.
- **Mesure sur 250 relevés** (collecte du 03/12/2026, 2 h 44 de collecte continue, notebook 1.1 exécuté le 07/12/2026) : environ 34,6 Ko de brut gzip et 28,6 Ko de Parquet par relevé ; 90,6 relevés stockés par heure (Vélib' publie souvent deux états à quelques secondes d'intervalle), soit environ 2 175 relevés par jour, **environ 75 Mo/jour de bruts et 62 Mo/jour de Parquet (environ 138 Mo/jour, 4 Go/mois)**. Remplace l'estimation précédente. À confirmer sur 24 h à 30 s.
- Petits fichiers (environ 2 200 Parquet/jour) : acceptable au niveau 1 ; **compaction** journalière prévue au niveau 2.

## 9. Points ouverts

- Cadence : **30 s depuis le 03/12/2026 à 15:36 UTC** (60 s auparavant). Le flux publie environ une fois par minute : en interrogeant deux fois plus souvent, chaque publication est captée au moins une fois ; la relecture d'une même publication est ignorée (`already_stored`). Coût : environ 1,3 Go/jour téléchargés, stockage inchangé (environ 1 relevé par minute). À confirmer en équipe.
- Conserver ou non les réponses brutes à long terme (place disque vs. possibilité de re-normaliser).
- Hôte permanent pour la collecte (VM école, serveur).

## 10. Source externe : archive DisPatch70 (constats du 03/12/2026, notebook 2.0)

| Élément | Valeur |
|---|---|
| Origine | Hugging Face `hulnegy/DisPatch70`, dossier `station_status/paris/smovengo/`, un fichier Parquet par mois (08/2023 à 07/2026, avec des trous) |
| Fichier étudié | `data/external/dispatch70/paris/2025/Sep.parquet`, 17,2 Mo, SHA-256 `39112dfa03efe98acd1e624e3669d30060991f14e39c89583f90c5fdc49ff169` |
| Licence | **Aucune déclarée** (ni sur Hugging Face, ni sur le dépôt d'origine `MaxHalford/bike-sharing-history`) : usage interne, pas de redistribution |
| Colonnes | `city`, `provider`, `station`, `longitude`, `latitude`, `commit_at` (UTC), `skipped_updates`, `bikes`, `stands`, `station_id` (texte), `capacity_ref` |
| Volume (09/2025) | 2 127 586 lignes, 1 476 identifiants, 2 622 instants de relevé |

Constats :

1. **Journal de changements** : une station n'apparaît à un instant que si son stock a changé. `skipped_updates` est exactement le nombre de relevés écoulés sans changement depuis la ligne précédente de la station.
2. **Cadence irrégulière** : 15,7 min en médiane (et non 12 min comme annoncé) ; 111 trous de plus de 30 min (74,7 h) sur le mois, dont 110 se terminent entre 2 h et 5 h, heure de Paris.
3. `station_id` correspond à **notre** `station_id` (1 466 sur 1 476 retrouvés dans notre référentiel), pas à `stationCode`.
4. Absents : type de vélo (mécanique / électrique), `is_installed`, `is_renting`, `is_returning`, `last_reported`.
5. 5 identifiants apparaissent à deux positions au même instant (18 706 lignes) : pour 4 d'entre eux, les positions sont distantes de 4 à 18 km (deux stations sous le même identifiant). Exclus.
6. 59 lignes sans `station_id` : exclues.

Correspondance des champs : `bikes` -> `num_bikes_available`, `stands` -> `num_docks_available`, `commit_at` -> instant d'observation (instant du relevé de l'archive, pas `lastUpdatedOther`), `capacity_ref` -> `capacity` (origine non documentée).
