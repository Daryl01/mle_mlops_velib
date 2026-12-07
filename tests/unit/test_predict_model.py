"""Prévision en direct et lecture des relevés récents, sur des séries SYNTHÉTIQUES périodiques (période d'un jour)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from src.data.recent import RecentStates
from src.features.build_features import add_calendar, add_target
from src.models.forecast import MLForecastModel
from src.models.predict_model import HistoryError, ServedModel, history_window, predict_at
from tests.unit.test_forecast import make_history

CAPACITY = pd.Series({"A": 20.0, "B": 30.0})


def fit_served(history: pd.DataFrame, cut: pd.Timestamp) -> tuple[ServedModel, MLForecastModel]:
    data = add_calendar(add_target(history, horizon_min=20, tolerance_min=1))
    lgbm = LGBMRegressor(n_estimators=30, min_child_samples=5, random_state=0, verbose=-1)
    model = MLForecastModel(history, CAPACITY, lgbm, "lgbm", target="delta").fit(data[data.target_ts < cut])
    return ServedModel(name="lgbm", run_id="test", forecasters=model.forecasters_), model


def write_snapshots(root, history: pd.DataFrame) -> None:
    """Un fichier par relevé, nommé comme ceux du collecteur (époque de publication)."""
    for ts, g in history.groupby("ts"):
        epoch = int(ts.timestamp())
        d = root / "interim" / "station_status" / f"date={ts:%Y-%m-%d}"
        d.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"station_id": g.station_id, "source_last_updated_utc": ts,
                      "num_bikes_available": g.bikes.astype("int16"),
                      "num_docks_available": g.docks.astype("int16")}).to_parquet(d / f"station_status_{epoch}.parquet")


def test_live_prediction_equals_offline_prediction_with_full_history():
    history = make_history(days=4)
    served, offline = fit_served(history, pd.Timestamp("2025-09-03", tz="UTC"))
    t = pd.Timestamp("2025-09-04 08:00", tz="UTC")
    live = predict_at(served, history[history.ts <= t], CAPACITY, t).set_index("station_id")
    full = add_target(history, horizon_min=20, tolerance_min=1)
    rows = full[full.ts == t].set_index("station_id")
    ref = offline.predict(rows.reset_index()).set_index(rows.index)
    assert live.history_complete.all() and (live.history_hours == 24).all()
    assert np.allclose(live.predicted_bikes, ref.pred_bikes.reindex(live.index))
    assert np.allclose(live.predicted_docks, ref.pred_docks.reindex(live.index))
    assert (live.target_time == t + pd.Timedelta(minutes=20)).all()


def test_short_history_is_flagged_and_too_short_is_refused():
    history = make_history(days=4)
    served, _ = fit_served(history, pd.Timestamp("2025-09-03", tz="UTC"))
    t = pd.Timestamp("2025-09-04 08:00", tz="UTC")
    recent = history[(history.ts <= t) & (history.ts >= t - pd.Timedelta(hours=3))]
    out = predict_at(served, recent, CAPACITY, t)
    assert not out.history_complete.any() and (out.history_hours == 3).all()
    with pytest.raises(HistoryError):
        predict_at(served, history[(history.ts <= t) & (history.ts >= t - pd.Timedelta(minutes=40))], CAPACITY, t)


def test_gap_in_collection_cuts_the_history():
    history = make_history(days=4)
    served, _ = fit_served(history, pd.Timestamp("2025-09-03", tz="UTC"))
    t = pd.Timestamp("2025-09-03 12:00", tz="UTC")
    gap = (history.ts > t - pd.Timedelta(hours=5)) & (history.ts < t - pd.Timedelta(hours=2))
    out = predict_at(served, history[(history.ts <= t) & ~gap], CAPACITY, t)
    assert (out.history_hours == 2).all()
    with pytest.raises(HistoryError):        # collecte arrêtée depuis plus de 30 min
        predict_at(served, history[history.ts <= t], CAPACITY, t + pd.Timedelta(hours=1))


def test_recent_states_reads_only_the_window_and_caches_files(tmp_path):
    history = make_history(days=1)
    write_snapshots(tmp_path, history)
    rs = RecentStates(tmp_path, ["A"])
    assert rs.latest_time() == history.ts.max()
    end = pd.Timestamp("2025-09-01 12:00", tz="UTC")
    states = rs.states(end - pd.Timedelta(hours=1), end)
    assert set(states.station_id) == {"A"} and len(states) == 7
    assert states.ts.min() == end - pd.Timedelta(hours=1) and states.ts.max() == end
    n_cached = len(rs._cache)
    rs.states(end - pd.Timedelta(hours=1), end)
    assert len(rs._cache) == n_cached


def test_recent_states_on_empty_collection(tmp_path):
    rs = RecentStates(tmp_path, ["A"])
    assert rs.latest_time() is None
    assert rs.states(*history_window(pd.Timestamp("2025-09-01", tz="UTC"))).empty
