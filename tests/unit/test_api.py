"""Tests de l'API FastAPI avec un modèle et une collecte SYNTHÉTIQUES (aucun appel réseau, aucune base MLflow)."""

from __future__ import annotations

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import Service, create_app
from src.data.recent import RecentStates
from tests.unit.test_forecast import make_history
from tests.unit.test_predict_model import fit_served, write_snapshots


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    root = tmp_path_factory.mktemp("collecte")
    history = make_history(days=3)
    served, _ = fit_served(history, pd.Timestamp("2025-09-03", tz="UTC"))
    write_snapshots(root, history[history.ts >= pd.Timestamp("2025-09-02 12:00", tz="UTC")])
    stations = pd.DataFrame({"station_id": ["A", "B"], "nom": ["Station A", "Station B"], "groupe": ["x", "y"],
                             "capacite": [20.0, 30.0], "lat": [48.85, 48.86], "lon": [2.35, 2.36]}
                            ).set_index("station_id")
    service = Service(model=served, stations=stations, recent=RecentStates(root, stations.index))
    with TestClient(create_app(service)) as c:
        yield c


def test_health_reports_model_and_stale_data(client):
    body = client.get("/health").json()
    assert body["model_name"] == "lgbm" and body["n_stations"] == 2
    assert body["status"] == "donnees_perimees"      # relevés synthétiques de 2025


def test_stations(client):
    body = client.get("/stations").json()
    assert [s["station_id"] for s in body] == ["A", "B"] and body[0]["capacity"] == 20


def test_predict_one_station_at_latest_data(client):
    r = client.get("/predict/A")
    assert r.status_code == 200
    body = r.json()
    assert body["station_id"] == "A" and body["name"] == "Station A"
    assert body["at"].startswith("2025-09-04T00:00") and body["target_time"].startswith("2025-09-04T00:20")
    assert isinstance(body["bike_available"], bool) and body["history_complete"] is True


def test_predict_all_at_given_time(client):
    r = client.get("/predict", params={"at": "2025-09-03T08:05:00Z"})
    assert r.status_code == 200
    assert {p["station_id"] for p in r.json()} == {"A", "B"}
    assert r.json()[0]["at"].startswith("2025-09-03T08:05")


def test_unknown_station_and_missing_history(client):
    assert client.get("/predict/Z").status_code == 404
    r = client.get("/predict/A", params={"at": "2025-08-01T08:00:00Z"})
    assert r.status_code == 503 and "relevé" in r.json()["detail"]
