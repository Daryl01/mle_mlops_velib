"""Indicateurs de surveillance au format Prometheus (route /metrics de l'API), lus par Grafana.

À chaque lecture par Prometheus (toutes les minutes), les prévisions enregistrées sont comparées à la réalité
(src/monitoring/match.py) sur deux fenêtres glissantes, la dernière heure et les dernières 24 h (selon l'instant
prévu T). Prometheus garde l'historique de ces valeurs : Grafana trace leur évolution.

Indicateurs (préfixe velib_) :
- data_age_minutes : âge du dernier relevé de la collecte (collecte arrêtée si > 30 min) ;
- last_forecast_age_minutes, last_forecast_history_complete : dernier passage du service de surveillance ;
- forecasts_checked{window} : nombre de prévisions comparées à la réalité ;
- mae{window, forecast, quantity} : erreur moyenne en nombre, du modèle et de la persistance, vélos et bornettes ;
- unavailable_recall{window, forecast, quantity} : part des stations vides (ou pleines) annoncées ;
- station_mae{station, name, forecast} : erreur moyenne sur les vélos par station, sur 24 h ;
- model_info{model_name, run_id, version} : modèle servi (version du registre MLflow).
"""

from __future__ import annotations

import math
from typing import Callable, Iterator

import pandas as pd
from prometheus_client.core import GaugeMetricFamily, Metric

from src.models.predict_model import Service
from src.monitoring.match import load_predictions, match_actuals, scores

WINDOWS = {"1h": pd.Timedelta(hours=1), "24h": pd.Timedelta(hours=24)}
QUANTITIES = {"bikes": "velos", "docks": "bornettes"}
FORECASTS = {"model": "modele", "persistence": "persistance"}
QUANT_FR = {"bikes": "velo", "docks": "bornette"}


def _value(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


class MonitoringCollector:
    """Collecteur Prometheus : recalcule les indicateurs à chaque lecture."""

    def __init__(self, service: Service, now: Callable[[], pd.Timestamp] | None = None):
        self.service = service
        self.now = now or (lambda: pd.Timestamp.now(tz="UTC"))

    def collect(self) -> Iterator[Metric]:
        now = self.now()
        s = self.service
        info = GaugeMetricFamily("velib_model_info", "Modèle servi (valeur 1)",
                                 labels=["model_name", "run_id", "version"])
        info.add_metric([s.model.name, s.model.run_id, s.model.version or "hors registre"], 1)
        yield info

        latest = s.recent.latest_time()
        age = GaugeMetricFamily("velib_data_age_minutes", "Âge du dernier relevé de la collecte (min)")
        age.add_metric([], math.nan if latest is None else (now - latest).total_seconds() / 60)
        yield age

        preds = load_predictions(s.recent.data_dir, since=now - WINDOWS["24h"] - pd.Timedelta(hours=1))
        last_age = GaugeMetricFamily("velib_last_forecast_age_minutes", "Âge de la dernière prévision enregistrée (min)")
        last_complete = GaugeMetricFamily("velib_last_forecast_history_complete",
                                          "1 si la dernière prévision avait 24 h d'historique")
        if preds.empty:
            last_age.add_metric([], math.nan)
            last_complete.add_metric([], math.nan)
        else:
            last = preds[preds["at"] == preds["at"].max()]
            last_age.add_metric([], (now - last["at"].iloc[0]).total_seconds() / 60)
            last_complete.add_metric([], float(last["history_complete"].all()))
        yield last_age
        yield last_complete

        checked = GaugeMetricFamily("velib_forecasts_checked", "Prévisions comparées à la réalité", labels=["window"])
        mae = GaugeMetricFamily("velib_mae", "Erreur moyenne en nombre (vélos ou bornettes)",
                                labels=["window", "forecast", "quantity"])
        recall = GaugeMetricFamily("velib_unavailable_recall", "Part des stations vides ou pleines annoncées",
                                   labels=["window", "forecast", "quantity"])
        station = GaugeMetricFamily("velib_station_mae", "Erreur moyenne sur les vélos par station (24 h)",
                                    labels=["station", "name", "forecast"])
        matched = pd.DataFrame()
        if not preds.empty:
            changes = s.recent.states(preds["at"].min(), now)
            matched = match_actuals(preds, changes)
        for window, span in WINDOWS.items():
            part = matched[matched["target_time"] > now - span] if not matched.empty else matched
            checked.add_metric([window], len(part))
            if part.empty:
                continue
            sc = scores(part, s.model.threshold)
            for fc, fc_fr in FORECASTS.items():
                row = sc.loc[(fc_fr, "tout")]
                for q, q_fr in QUANTITIES.items():
                    mae.add_metric([window, fc, q], _value(row[f"mae_{q_fr}"]))
                    recall.add_metric([window, fc, q], _value(row[f"{QUANT_FR[q]}_rappel_indispo"]))
            if window == "24h":
                names = s.stations["nom"]
                for sid, g in part.groupby("station_id"):
                    errs = {"model": (g["predicted_bikes"] - g["actual_bikes"]).abs().mean(),
                            "persistence": (g["current_bikes"] - g["actual_bikes"]).abs().mean()}
                    for fc, v in errs.items():
                        station.add_metric([str(sid), str(names.get(sid, sid)), fc], float(v))
        yield checked
        yield mae
        yield recall
        yield station
