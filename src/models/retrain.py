"""Réentraînement automatique : un modèle candidat est appris, comparé au modèle en production, promu s'il fait au
moins aussi bien.

Déroulé d'un passage (python -m src.models.retrain) :
1. données : l'archive DisPatch70 (params.yaml, partie data) et notre collecte (data/interim), découpée en périodes
   sans trou de plus de `max_age_min` (chaque période est une série à part : aucun retard ne franchit un trou) ;
2. période de contrôle : les dernières `holdout_h` heures de la collecte, jamais vues par le candidat ;
3. candidat : même recette que le modèle servi (params.yaml, partie models), appris sur l'archive et sur la collecte
   antérieure à la période de contrôle ;
4. comparaison sur la période de contrôle, dans les conditions du service (historique limité à la période sans trou
   en cours, au moins 70 min) : candidat, modèle en production et persistance ;
5. décision : le candidat est promu si l'erreur moyenne (vélos + bornettes) est inférieure ou égale à celle du modèle
   en production, et si la période de contrôle compte au moins `min_holdout_rows` prévisions. Promu = nouvelle version
   du modèle enregistré dans MLflow, marquée `production` ; l'API et la surveillance la chargent d'elles-mêmes.

Chaque passage qui va jusqu'à l'entraînement donne un run MLflow (expérience `retrain.experiment`) : paramètres,
scores des trois prévisions, décision et raison. Le registre garde toutes les versions : retour arrière possible.

Lancement : python -m src.models.retrain                       un passage
            python -m src.models.retrain --daily                tous les jours à `retrain.daily_at` (heure de Paris)
            python -m src.models.retrain --set-production 1     remet la version 1 en production (retour arrière)
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from src.data.recent import RecentStates
from src.features.build_features import TZ, make_grid_dataset, regular_grid, staleness_min, states_at
from src.logging_utils import log_event, setup_logging
from src.models.evaluate import evaluate
from src.models.forecast import make_forecaster, predict_on_history, to_series, _local_naive
from src.models.predict_model import (DAY_STEPS, MIN_HISTORY_MIN, PRODUCTION_ALIAS, ROOT, artifact_path, load_run,
                                      resolve_run)
from src.models.train_model import _flat, load_params, make_estimator, prepare, setup_mlflow

LOGGER = logging.getLogger("velib.retrain")
SCORE = ["mae_velos", "mae_bornettes"]       # critère de promotion : somme des deux erreurs moyennes


def retrain_config(params: dict[str, Any]) -> dict[str, Any]:
    cfg = {"experiment": "velib-t20-reentrainement", "registered_model": "velib-t20", "holdout_h": 24,
           "min_holdout_rows": 500, "daily_at": "03:30"}
    cfg.update(params.get("retrain", {}))
    cfg.setdefault("model", params.get("serving", {}).get("model", "lightgbm_variation"))
    return cfg


# --- données -------------------------------------------------------------------------------------------------------

def collection_segments(changes: pd.DataFrame, stations: list[str], freq: str, max_age_min: float) -> pd.DataFrame:
    """États de la collecte sur la grille, seulement aux instants frais, avec le numéro de période sans trou
    (`segment`) et le début de cette période (`segment_start`)."""
    if changes.empty:
        return pd.DataFrame(columns=["station_id", "ts", "bikes", "docks", "segment", "segment_start"])
    instants = pd.DatetimeIndex(changes["ts"].drop_duplicates().sort_values())
    grid = regular_grid(instants.min(), instants.max(), freq)
    age = staleness_min(grid, instants)
    fresh = age.le(max_age_min)
    segment = (~fresh).cumsum()                      # un instant trop ancien termine la période en cours
    info = pd.DataFrame({"segment": segment, "fresh": fresh}, index=grid)[fresh]
    info["segment_start"] = info.index.to_series().groupby(info["segment"]).transform("min")
    states = states_at(changes, info.index, stations)
    return states.join(info[["segment", "segment_start"]], on="ts")


def series_of(states: pd.DataFrame, value: str, capacity: pd.Series, tag: str) -> pd.DataFrame:
    """Format mlforecast ; chaque période sans trou devient une série `<station>#<tag><segment>`."""
    out = to_series(states, value, capacity)
    if "segment" in states:
        seg = states.sort_values(["station_id", "ts"])["segment"].astype(str).to_numpy()
        out["unique_id"] = out["unique_id"] + f"#{tag}" + seg
    else:
        out["unique_id"] = out["unique_id"] + f"#{tag}"
    return out.sort_values(["unique_id", "ds"], ignore_index=True)


def holdout_rows(collection: pd.DataFrame, stations: list[str], freq: str, horizon_min: int, max_age_min: float,
                 start: pd.Timestamp, segments: pd.DataFrame) -> pd.DataFrame:
    """Prévisions à noter : instant t dans la période de contrôle, état frais à t et à T, et au moins 70 min de
    relevés sans trou avant t (sinon le service refuse de prévoir)."""
    _, data = make_grid_dataset(collection, stations, freq, horizon_min, max_age_min)
    rows = data[data.fresh & (data.ts >= start)]
    seg = segments.drop_duplicates("ts").set_index("ts")["segment_start"]
    seg_start = rows["ts"].map(seg)
    enough = (rows["ts"] - seg_start) >= pd.Timedelta(minutes=MIN_HISTORY_MIN)
    return rows[enough.fillna(False).astype(bool)].reset_index(drop=True)


def forecast_rows(forecasters: dict, name: str, target: str, series: dict[str, pd.DataFrame], rows: pd.DataFrame,
                  horizon_min: int) -> pd.DataFrame:
    """Prévision d'un modèle mlforecast pour chaque ligne (station, T) de `rows`, au format de evaluate()."""
    key = pd.MultiIndex.from_arrays([rows["station_id"].astype(str), _local_naive(rows["target_ts"])])
    out = {}
    for value in ["bikes", "docks"]:
        pred = predict_on_history(forecasters[value], name, series[value], horizon_min, target, dropna=False)
        pred.index = pd.MultiIndex.from_arrays([pred.index.get_level_values(0).str.split("#").str[0],
                                                pred.index.get_level_values(1)])
        pred = pred[~pred.index.duplicated(keep="last")]
        out[value] = pred.reindex(key).clip(lower=0).to_numpy()
    return pd.DataFrame({"pred_bikes": out["bikes"], "pred_docks": out["docks"],
                         "p_bike": (out["bikes"] >= 0.5).astype(float), "p_dock": (out["docks"] >= 0.5).astype(float)},
                        index=rows.index)


def persistence_rows(rows: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"pred_bikes": rows["bikes"], "pred_docks": rows["docks"],
                         "p_bike": (rows["bikes"] >= 1).astype(float), "p_dock": (rows["docks"] >= 1).astype(float)},
                        index=rows.index)


# --- registre MLflow -----------------------------------------------------------------------------------------------

def ensure_production(params: dict[str, Any], root: Path, cfg: dict[str, Any]) -> tuple[str, str]:
    """Version en production du modèle enregistré ; au premier passage, le modèle servi jusque-là (dernier run
    `serving.model` de l'entraînement sur l'archive) est inscrit comme version 1. Retourne (run_id, version)."""
    run_id, version = resolve_run(params, root, cfg["model"])
    if version is not None:
        return run_id, version
    client = MlflowClient()
    try:
        client.create_registered_model(cfg["registered_model"],
                                       description="Prévision Vélib' à t + 20 min (vélos et bornettes)")
    except MlflowException:
        pass                                          # déjà créé
    mv = client.create_model_version(cfg["registered_model"], source=mlflow.get_run(run_id).info.artifact_uri + "/model",
                                     run_id=run_id, description="modèle de départ : entraînement sur l'archive")
    client.set_registered_model_alias(cfg["registered_model"], PRODUCTION_ALIAS, mv.version)
    log_event(LOGGER, logging.INFO, "production_initialized", run_id=run_id, version=mv.version)
    return run_id, str(mv.version)


def set_production(params: dict[str, Any], root: Path, version: str) -> None:
    """Retour arrière (ou avance) manuel : marque la version donnée comme production."""
    setup_mlflow(params, root)
    cfg = retrain_config(params)
    MlflowClient().set_registered_model_alias(cfg["registered_model"], PRODUCTION_ALIAS, str(version))
    log_event(LOGGER, logging.INFO, "production_set", version=str(version))


# --- un passage ----------------------------------------------------------------------------------------------------

def retrain(params: dict[str, Any], root: Path = ROOT, data_dir: Path | None = None,
            now: pd.Timestamp | None = None) -> dict[str, Any]:
    """Un passage complet. Retourne un résumé : decision (promu, garde, refuse), raison, scores, run_id, version."""
    cfg = retrain_config(params)
    d = params["data"]
    freq, horizon, max_age = d["freq"], int(d["horizon_min"]), float(d["max_age_min"])
    threshold = float(params.get("threshold", 0.5))
    data_dir = Path(data_dir or os.environ.get("VELIB_DATA_DIR") or root / params.get("serving", {}).get("data_dir",
                                                                                                         "data"))
    stations = pd.read_csv(root / d["stations"], dtype={"station_id": str}).set_index("station_id")
    ids, capacity = list(stations.index), stations["capacite"]

    # 1. collecte et période de contrôle
    collection = RecentStates(data_dir, ids).states(None, now)
    if collection.empty:
        return _refuse("collecte vide")
    latest = collection["ts"].max()
    start = latest - pd.Timedelta(hours=float(cfg["holdout_h"]))
    segments = collection_segments(collection, ids, freq, max_age)
    rows = holdout_rows(collection, ids, freq, horizon, max_age, start, segments)
    if len(rows) < int(cfg["min_holdout_rows"]):
        return _refuse(f"période de contrôle trop courte : {len(rows)} prévisions notables "
                       f"(au moins {cfg['min_holdout_rows']}) sur les {cfg['holdout_h']} dernières heures")

    # 2. modèle en production (inscrit comme version 1 au premier passage)
    prod_run_id, prod_version = ensure_production(params, root, cfg)
    prod = load_run(params, root, prod_run_id, prod_version)

    # 3. candidat : archive + collecte antérieure à la période de contrôle
    spec = next(s for s in params["models"] if s["name"] == cfg["model"])
    archive = prepare(params, root)
    train_coll = segments[segments.ts < start]
    # une période de moins de 24 h ne donne aucune ligne complète (retard de la veille) : elle est écartée
    size = train_coll.groupby("segment")["ts"].transform("nunique")
    train_coll = train_coll[size >= DAY_STEPS + 3]
    candidate = {}
    for value in ["bikes", "docks"]:
        parts = [series_of(archive["history"], value, capacity, "archive")]
        if not train_coll.empty:
            parts.append(series_of(train_coll, value, capacity, "c"))
        fc = make_forecaster({spec["name"]: make_estimator(spec)}, horizon, spec.get("target", "level"))
        fc.fit(pd.concat(parts, ignore_index=True), static_features=["capacite"])
        candidate[value] = fc
    n_train_coll = int(train_coll["segment"].nunique())

    # 4. comparaison sur la période de contrôle (historique : la période sans trou en cours)
    series = {v: series_of(segments, v, capacity, "c") for v in ["bikes", "docks"]}
    preds = {"candidat": forecast_rows(candidate, spec["name"], spec.get("target", "level"), series, rows, horizon),
             "production": forecast_rows(prod.forecasters, prod.name, prod.target, series, rows, horizon),
             "persistance": persistence_rows(rows)}
    ok = pd.concat([p[["pred_bikes", "pred_docks"]] for p in preds.values()], axis=1).notna().all(axis=1)
    scores = pd.DataFrame({k: evaluate(rows[ok], p[ok], threshold) for k, p in preds.items()}).T
    cand_score, prod_score = (float(scores.loc[k, SCORE].sum()) for k in ["candidat", "production"])
    promote = int(ok.sum()) >= int(cfg["min_holdout_rows"]) and cand_score <= prod_score
    reason = (f"candidat {cand_score:.3f} {'<=' if promote else '>'} production {prod_score:.3f} "
              f"(erreur moyenne vélos + bornettes sur {int(ok.sum())} prévisions)")

    # 5. run MLflow, artefact, et promotion éventuelle
    exp_id = setup_mlflow(params, root, cfg["experiment"])
    with mlflow.start_run(experiment_id=exp_id, run_name=f"{spec['name']}-reentrainement") as active:
        run_id = active.info.run_id
        mlflow.log_params({**_flat(spec), "holdout_h": cfg["holdout_h"], "min_holdout_rows": cfg["min_holdout_rows"],
                           "holdout_start": start.isoformat(), "holdout_end": latest.isoformat(),
                           "production_before": f"v{prod_version} ({prod_run_id})"})
        mlflow.log_metrics({f"holdout_{k}_{m}": float(scores.loc[k, m])
                            for k in scores.index for m in ["n", *SCORE, "velo_rappel_indispo",
                                                            "bornette_rappel_indispo"]})
        mlflow.log_metric("collection_series_24h", n_train_coll)
        mlflow.set_tags({"decision": "promu" if promote else "garde", "raison": reason,
                         "archive_sha256": archive["info"]["archive_sha256"]})
        # écrit directement à l'emplacement lu par le service : la base garde le chemin du poste qui a créé
        # l'expérience, qui n'est pas le même dans un conteneur
        path = artifact_path(params, root, run_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(candidate, path)
        artifact_uri = active.info.artifact_uri
    version = None
    if promote:
        client = MlflowClient()
        mv = client.create_model_version(cfg["registered_model"], source=artifact_uri + "/model", run_id=run_id,
                                         description=reason)
        client.set_registered_model_alias(cfg["registered_model"], PRODUCTION_ALIAS, mv.version)
        version = str(mv.version)
    out = {"decision": "promu" if promote else "garde", "raison": reason, "scores": scores, "run_id": run_id,
           "version": version, "production_avant": prod_version}
    log_event(LOGGER, logging.INFO, "retrain_done", decision=out["decision"], reason=reason, run_id=run_id,
              version=version)
    return out


def _refuse(reason: str) -> dict[str, Any]:
    log_event(LOGGER, logging.WARNING, "retrain_skipped", reason=reason)
    return {"decision": "refuse", "raison": reason, "scores": None, "run_id": None, "version": None}


def seconds_to_daily(at: str, now: pd.Timestamp | None = None) -> float:
    """Secondes jusqu'au prochain passage quotidien à l'heure `at` (HH:MM, heure de Paris)."""
    now = (now or pd.Timestamp.now(tz="UTC")).tz_convert(TZ)
    hh, mm = (int(x) for x in at.split(":"))
    nxt = now.normalize() + pd.Timedelta(hours=hh, minutes=mm)
    if nxt <= now:
        nxt += pd.Timedelta(days=1)
    return (nxt - now).total_seconds()


def wait_until_daily(at: str, chunk_s: float = 300) -> None:
    """Attend l'heure du passage par tranches de 5 min, en relisant l'horloge à chaque fois : si le poste a été mis
    en veille, le passage a lieu au réveil au lieu d'être décalé de la durée de la veille."""
    target = time.time() + seconds_to_daily(at)
    while (left := target - time.time()) > 0:
        time.sleep(min(left, chunk_s))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--daily", action="store_true", help="un passage par jour à retrain.daily_at (heure de Paris)")
    parser.add_argument("--set-production", metavar="VERSION", help="met cette version du registre en production")
    parser.add_argument("--min-holdout-rows", type=int, help="remplace retrain.min_holdout_rows")
    args = parser.parse_args()
    setup_logging(os.environ.get("VELIB_LOG_LEVEL", "INFO"))
    params = load_params(ROOT / "params.yaml")
    if args.min_holdout_rows is not None:
        params.setdefault("retrain", {})["min_holdout_rows"] = args.min_holdout_rows
    if args.set_production:
        set_production(params, ROOT, args.set_production)
        print(f"version {args.set_production} en production")
        return
    while True:
        if args.daily:
            at = retrain_config(params)["daily_at"]
            log_event(LOGGER, logging.INFO, "retrain_waiting", seconds=round(seconds_to_daily(at)))
            wait_until_daily(at)
        try:
            res = retrain(params)
        except Exception as exc:                     # un passage raté ne doit pas arrêter le service quotidien
            if not args.daily:
                raise
            LOGGER.exception("retrain_failed: %s", exc)
            continue
        print(f"décision : {res['decision']} ; {res['raison']}")
        if res["scores"] is not None:
            print(res["scores"][["n", *SCORE, "velo_rappel_indispo", "bornette_rappel_indispo"]].round(3).to_string())
        if not args.daily:
            return


if __name__ == "__main__":
    main()
