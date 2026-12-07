"""API de prévision : y aura-t-il un vélo et une bornette libre à cette station dans 20 min ?

Lancement (depuis la racine du dépôt, environnement activé) :

    uvicorn src.api.main:app --port 8000

Documentation interactive : http://127.0.0.1:8000/docs

Réglages : partie `serving` de params.yaml ; la variable d'environnement VELIB_DATA_DIR (dossier de la collecte)
et VELIB_MODEL_NAME (nom du run MLflow servi) les remplacent si elles sont définies.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.data.recent import RecentStates
from src.models.predict_model import HistoryError, ServedModel, history_window, load_from_mlflow, predict_at

ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Service:
    """Ce dont l'API a besoin : le modèle, les stations servies et l'accès aux relevés de la collecte."""

    model: ServedModel
    stations: pd.DataFrame          # index station_id ; colonnes nom, groupe, capacite, lat, lon
    recent: RecentStates
    max_age_min: float = 30

    def predict(self, at: pd.Timestamp | None) -> pd.DataFrame:
        if at is None:
            at = self.recent.latest_time()
            if at is None:
                raise HistoryError("la collecte est vide : lancer python -m src.data.make_dataset")
        changes = self.recent.states(*history_window(at))
        return predict_at(self.model, changes, self.stations["capacite"], at, self.max_age_min)


def build_service(root: Path = ROOT) -> Service:
    from src.models.train_model import load_params

    params = load_params(root / "params.yaml")
    serving = params.get("serving", {})
    stations = pd.read_csv(root / params["data"]["stations"], dtype={"station_id": str}).set_index("station_id")
    data_dir = Path(os.environ.get("VELIB_DATA_DIR") or root / serving.get("data_dir", "data"))
    model = load_from_mlflow(params, root, os.environ.get("VELIB_MODEL_NAME") or serving.get("model"))
    return Service(model=model, stations=stations, recent=RecentStates(data_dir, stations.index),
                   max_age_min=float(params["data"].get("max_age_min", 30)))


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
        latest = s.recent.latest_time()
        age = None if latest is None else round((pd.Timestamp.now(tz="UTC") - latest).total_seconds() / 60, 1)
        status = "ok" if age is not None and age <= s.max_age_min else "donnees_perimees"
        return Health(status=status, model_name=s.model.name, model_run_id=s.model.run_id,
                      n_stations=len(s.stations), latest_data=latest, data_age_min=age)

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
