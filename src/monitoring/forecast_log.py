"""Journal des prévisions : toutes les 10 min, la prévision à 20 min des stations servies est enregistrée.

Ce journal est la base de la surveillance : 20 min plus tard, la collecte dit ce qui s'est réellement passé, et
src/monitoring/match.py compare les deux. Les prévisions sont faites systématiquement, indépendamment des requêtes
reçues par l'API, pour que la mesure ne dépende pas de qui interroge l'API ni quand.

Fichiers : data/predictions/date=AAAA-MM-JJ/predictions_<époque de t>.parquet (un fichier par instant t, hors Git).

Lancement : python -m src.monitoring.forecast_log            (en continu, toutes les 10 min)
            python -m src.monitoring.forecast_log --once     (une seule fois)
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.data.storage import atomic_write_bytes
from src.logging_utils import log_event, setup_logging
from src.models.predict_model import ROOT, HistoryError, Service, build_service

PREDICTIONS = "predictions"


def prediction_path(data_dir: Path, at: pd.Timestamp) -> Path:
    t = at.tz_convert("UTC")
    return Path(data_dir) / PREDICTIONS / f"date={t:%Y-%m-%d}" / f"{PREDICTIONS}_{int(t.timestamp())}.parquet"


def log_once(service: Service, data_dir: Path, at: pd.Timestamp | None = None) -> Path | None:
    """Prévoit pour toutes les stations à `at` (par défaut le dernier relevé) et l'enregistre.

    Retourne le fichier écrit, ou None si l'historique ne permet pas de prévoir (la raison est journalisée).
    Une prévision déjà enregistrée pour le même instant n'est pas réécrite.
    """
    logger = logging.getLogger("velib.monitoring")
    try:
        df = service.predict(at)
    except HistoryError as exc:
        log_event(logger, logging.WARNING, "forecast_skipped", reason=str(exc))
        return None
    path = prediction_path(data_dir, df["at"].iloc[0])
    if path.exists():
        return path
    df = df.assign(model_name=service.model.name, model_run_id=service.model.run_id,
                   logged_at=pd.Timestamp.now(tz="UTC"))
    buf = io.BytesIO()
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), buf)
    atomic_write_bytes(path, buf.getvalue())
    log_event(logger, logging.INFO, "forecast_logged", at=df["at"].iloc[0].isoformat(), n_stations=len(df),
              history_complete=bool(df["history_complete"].all()), path=str(path))
    return path


def seconds_to_next(interval_min: float, offset_s: float = 60, now: float | None = None) -> float:
    """Attente jusqu'au prochain multiple de `interval_min` (heure ronde), plus un décalage pour laisser la collecte
    enregistrer le relevé de l'instant."""
    now = time.time() if now is None else now
    period = interval_min * 60
    return (period - (now - offset_s) % period) % period or period


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--once", action="store_true", help="une seule prévision, puis arrêt")
    parser.add_argument("--interval-min", type=float, default=10)
    args = parser.parse_args()
    data_dir = Path(os.environ.get("VELIB_DATA_DIR") or ROOT / "data")
    setup_logging(os.environ.get("VELIB_LOG_LEVEL", "INFO"))
    service = build_service()
    log_event(logging.getLogger("velib.monitoring"), logging.INFO, "monitoring_started",
              model_name=service.model.name, model_run_id=service.model.run_id, interval_min=args.interval_min)
    log_once(service, data_dir)
    while not args.once:
        time.sleep(seconds_to_next(args.interval_min))
        log_once(service, data_dir)


if __name__ == "__main__":
    main()
