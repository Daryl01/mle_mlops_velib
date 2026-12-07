"""Journal des prévisions et appariement avec la réalité, sur une collecte et un modèle SYNTHÉTIQUES."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.recent import RecentStates
from src.models.predict_model import Service
from src.monitoring.forecast_log import log_once, seconds_to_next
from src.monitoring.match import load_predictions, match_actuals, scores, scores_by
from tests.unit.test_forecast import make_history
from tests.unit.test_predict_model import fit_served, write_snapshots


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    root = tmp_path_factory.mktemp("surveillance")
    history = make_history(days=3)
    served, _ = fit_served(history, pd.Timestamp("2025-09-03", tz="UTC"))
    write_snapshots(root, history[history.ts >= pd.Timestamp("2025-09-02 00:00", tz="UTC")])
    stations = pd.DataFrame({"nom": ["A", "B"], "groupe": ["x", "y"], "capacite": [20.0, 30.0], "lat": [0.0, 0.0],
                             "lon": [0.0, 0.0]}, index=pd.Index(["A", "B"], name="station_id"))
    service = Service(model=served, stations=stations, recent=RecentStates(root, stations.index))
    instants = pd.date_range("2025-09-03 06:00", periods=12, freq="10min", tz="UTC")
    paths = [log_once(service, root, at) for at in instants]
    return root, history, service, paths


def test_each_forecast_is_logged_once(setup):
    root, _, service, paths = setup
    assert all(p is not None and p.exists() for p in paths) and len(set(paths)) == 12
    assert log_once(service, root, pd.Timestamp("2025-09-03 06:00", tz="UTC")) == paths[0]   # pas de doublon
    preds = load_predictions(root)
    assert len(preds) == 24 and set(preds.station_id) == {"A", "B"}
    assert (preds.model_name == "lgbm").all() and preds.history_complete.all()


def test_missing_history_is_skipped(setup):
    root, _, service, _ = setup
    assert log_once(service, root, pd.Timestamp("2025-08-01", tz="UTC")) is None


def test_match_reads_reality_at_target_time(setup):
    root, history, _, _ = setup
    preds = load_predictions(root)
    changes = RecentStates(root, ["A", "B"]).states(preds["at"].min(), preds["target_time"].max())
    matched = match_actuals(preds, changes)
    assert len(matched) == 24 and (matched.actual_age_min == 0).all()
    truth = history.set_index(["station_id", "ts"])["bikes"]
    expected = truth.reindex(pd.MultiIndex.from_arrays([matched.station_id, matched.target_time])).to_numpy()
    assert np.array_equal(matched.actual_bikes.to_numpy(), expected)


def test_unknown_reality_is_not_scored(setup):
    root, _, _, _ = setup
    preds = load_predictions(root)
    changes = RecentStates(root, ["A", "B"]).states(preds["at"].min(), preds["target_time"].max())
    # la collecte s'arrête 30 min avant la dernière cible : ces prévisions ne sont pas encore vérifiables
    cut = preds["target_time"].max() - pd.Timedelta(minutes=30)
    assert len(match_actuals(preds, changes[changes.ts <= cut])) == 2 * 9
    # un trou de collecte autour des cibles : réalité trop ancienne, lignes écartées
    start, end = pd.Timestamp("2025-09-03 06:15", tz="UTC"), pd.Timestamp("2025-09-03 07:35", tz="UTC")
    hole = (changes.ts > start) & (changes.ts < end)
    assert len(match_actuals(preds, changes[~hole])) < 24


def test_scores_compare_model_and_persistence(setup):
    root, _, _, _ = setup
    preds = load_predictions(root)
    matched = match_actuals(preds, RecentStates(root, ["A", "B"]).states(preds["at"].min(), preds["target_time"].max()))
    s = scores(matched)
    assert set(s.index.get_level_values(0)) == {"modele", "persistance"}
    pers = s.loc[("persistance", "tout")]
    assert pers["mae_velos"] == pytest.approx(np.mean(np.abs(matched.current_bikes - matched.actual_bikes)))
    by_station = scores_by(matched, "station")
    assert list(by_station.index) == ["A", "B"] and (by_station["n"] == 12).all()
    assert len(scores_by(matched, "hour")) == 3


def test_seconds_to_next_aligns_on_round_minutes():
    t0 = pd.Timestamp("2026-12-07 12:00:00", tz="UTC").timestamp()
    assert seconds_to_next(10, offset_s=60, now=t0) == 60          # 12:01
    assert seconds_to_next(10, offset_s=60, now=t0 + 61) == 599    # 12:11
    assert seconds_to_next(10, offset_s=60, now=t0 + 60) == 600


def test_prometheus_metrics_compare_model_and_persistence(setup):
    from prometheus_client import CollectorRegistry

    from src.monitoring.metrics import MonitoringCollector

    root, _, service, _ = setup
    registry = CollectorRegistry()
    registry.register(MonitoringCollector(service, now=lambda: pd.Timestamp("2025-09-03 08:00", tz="UTC")))
    get = registry.get_sample_value
    assert get("velib_model_info", {"model_name": "lgbm", "run_id": "test", "version": "hors registre"}) == 1
    assert get("velib_last_forecast_age_minutes") == 10          # dernière prévision à 07:50
    assert get("velib_last_forecast_history_complete") == 1
    assert get("velib_forecasts_checked", {"window": "24h"}) == 2 * 11   # cibles de 06:20 à 08:00 inclus
    assert get("velib_forecasts_checked", {"window": "1h"}) == 2 * 6
    pers = get("velib_mae", {"window": "24h", "forecast": "persistence", "quantity": "bikes"})
    assert pers is not None and pers >= 0
    assert get("velib_station_mae", {"station": "A", "name": "A", "forecast": "model"}) is not None


def test_metrics_route_of_the_api(setup):
    from fastapi.testclient import TestClient

    from src.api.main import create_app

    _, _, service, _ = setup
    with TestClient(create_app(service)) as client:
        r = client.get("/metrics")
    assert r.status_code == 200 and "velib_data_age_minutes" in r.text and "velib_model_info" in r.text
