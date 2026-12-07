"""API de prévision : y aura-t-il un vélo et une bornette libre à cette station dans 20 min ?

Lancement (depuis la racine du dépôt, environnement activé) :

    uvicorn src.api.main:app --port 8000

Documentation interactive : http://127.0.0.1:8000/docs ; indicateurs de surveillance : /metrics (lus par Prometheus)

Réglages : partie `serving` de params.yaml ; la variable d'environnement VELIB_DATA_DIR (dossier de la collecte)
et VELIB_MODEL_NAME (nom du run MLflow servi) les remplacent si elles sont définies.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, generate_latest
from pydantic import BaseModel, Field

from src.models.predict_model import HistoryError, Service, build_service
from src.monitoring.metrics import MonitoringCollector

__all__ = ["Service", "build_service", "create_app", "app"]


class Station(BaseModel):
    station_id: str
    name: str
    group: str
    capacity: int
    lat: float
    lon: float


class Prediction(BaseModel):
    station_id: str
    name: str
    at: datetime = Field(description="instant t de la prévision (UTC), arrondi à la minute")
    target_time: datetime = Field(description="instant prévu T = t + 20 min (UTC)")
    current_bikes: int
    current_docks: int
    predicted_bikes: float
    predicted_docks: float
    bike_available: bool = Field(description="au moins un vélo prévu à T (nombre prévu d'au moins 0,5)")
    dock_available: bool = Field(description="au moins une bornette libre prévue à T")
    data_age_min: float = Field(description="âge du dernier relevé de la collecte à t")
    history_hours: float = Field(description="durée d'historique sans trou utilisée (24 h attendues)")
    history_complete: bool = Field(description="faux : il manque l'état de la veille, prévision moins sûre")
    model_name: str
    model_run_id: str


class Health(BaseModel):
    status: str
    model_name: str
    model_run_id: str
    model_version: str | None = Field(None, description="version du registre MLflow (alias production)")
    n_stations: int
    latest_data: datetime | None
    data_age_min: float | None


def _parse_at(at: datetime | None) -> pd.Timestamp | None:
    if at is None:
        return None
    ts = pd.Timestamp(at)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def create_app(service: Service | None = None) -> FastAPI:
    """Application FastAPI ; `service` est fourni par les tests, sinon construit au démarrage."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = service or build_service()
        app.state.registry = CollectorRegistry()
        app.state.registry.register(MonitoringCollector(app.state.service))
        yield

    app = FastAPI(title="Vélib' : disponibilité à 20 min", version="0.1.0", lifespan=lifespan,
                  description="Prévision, pour une station, d'au moins un vélo et une bornette libre dans 20 min.")

    def svc() -> Service:
        return app.state.service

    def to_predictions(df: pd.DataFrame) -> list[Prediction]:
        s, names = svc(), svc().stations["nom"]
        return [Prediction(**row, name=names[row["station_id"]], model_name=s.model.name,
                           model_run_id=s.model.run_id)
                for row in df.to_dict(orient="records")]

    @app.get("/health", response_model=Health, summary="État du service")
    def health() -> Health:
        s = svc()
        s.maybe_reload()
        latest = s.recent.latest_time()
        age = None if latest is None else round((pd.Timestamp.now(tz="UTC") - latest).total_seconds() / 60, 1)
        status = "ok" if age is not None and age <= s.max_age_min else "donnees_perimees"
        return Health(status=status, model_name=s.model.name, model_run_id=s.model.run_id,
                      model_version=s.model.version, n_stations=len(s.stations), latest_data=latest, data_age_min=age)

    @app.get("/metrics", summary="Indicateurs de surveillance (format Prometheus)", response_class=Response)
    def metrics() -> Response:
        return Response(generate_latest(app.state.registry), media_type=CONTENT_TYPE_LATEST)

    @app.get("/stations", response_model=list[Station], summary="Stations servies")
    def stations() -> list[Station]:
        st = svc().stations.reset_index()
        return [Station(station_id=r.station_id, name=r.nom, group=r.groupe, capacity=int(r.capacite),
                        lat=r.lat, lon=r.lon) for r in st.itertuples()]

    at_query = Query(None, description="instant de la prévision (ISO 8601, UTC si pas de fuseau) ; "
                                       "par défaut le dernier relevé de la collecte")

    @app.get("/predict", response_model=list[Prediction], summary="Prévision pour toutes les stations servies")
    def predict_all(at: datetime | None = at_query) -> list[Prediction]:
        try:
            return to_predictions(svc().predict(_parse_at(at)))
        except HistoryError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    @app.get("/predict/{station_id}", response_model=Prediction, summary="Prévision pour une station")
    def predict_one(station_id: str, at: datetime | None = at_query) -> Prediction:
        if station_id not in svc().stations.index:
            raise HTTPException(status_code=404, detail=f"station {station_id} non servie (voir /stations)")
        try:
            df = svc().predict(_parse_at(at))
        except HistoryError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        row = df[df.station_id == station_id]
        if row.empty:
            raise HTTPException(status_code=503, detail=f"aucun relevé récent pour la station {station_id}")
        return to_predictions(row)[0]

    return app


app = create_app()
