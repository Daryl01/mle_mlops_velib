"""Tests du modèle mlforecast sur une série SYNTHÉTIQUE périodique (période d'un jour)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.features.build_features import add_calendar, add_target, regular_grid, staleness_min
from src.models.forecast import MLForecastModel


def make_history(days: int = 4) -> pd.DataFrame:
    grid = regular_grid(pd.Timestamp("2025-09-01 00:00", tz="UTC"), pd.Timestamp("2025-09-01", tz="UTC")
                        + pd.Timedelta(days=days), "10min")
    frames = []
    for sid, cap in [("A", 20), ("B", 30)]:
        phase = np.arange(len(grid)) % 144
        bikes = np.round(cap / 2 + cap / 2 * np.sin(2 * np.pi * phase / 144)).astype(int)
        frames.append(pd.DataFrame({"station_id": sid, "ts": grid, "bikes": bikes, "docks": cap - bikes}))
    return pd.concat(frames, ignore_index=True)


def test_regular_grid_and_staleness():
    grid = regular_grid(pd.Timestamp("2025-09-01 00:03", tz="UTC"), pd.Timestamp("2025-09-01 00:41", tz="UTC"))
    assert list(grid.minute) == [10, 20, 30, 40]
    age = staleness_min(grid, pd.DatetimeIndex([pd.Timestamp("2025-09-01 00:05", tz="UTC")]))
    assert age.tolist() == [5, 15, 25, 35]


@pytest.mark.parametrize("target", ["level", "delta"])
def test_mlforecast_model_learns_periodic_series(target):
    history = make_history()
    data = add_calendar(add_target(history, horizon_min=20, tolerance_min=1))
    cut = pd.Timestamp("2025-09-04", tz="UTC")
    train, test = data[data.target_ts < cut], data[data.ts >= cut]
    capacity = pd.Series({"A": 20.0, "B": 30.0})
    model = MLForecastModel(history, capacity, LinearRegression(), "lineaire", target=target).fit(train)
    pred = model.predict(test)
    assert len(pred) == len(test) and pred.notna().all().all()
    assert np.mean(np.abs(pred.pred_bikes - test.target_bikes)) < 1.0


def test_predict_requires_fit():
    with pytest.raises(RuntimeError):
        MLForecastModel(make_history(1), pd.Series({"A": 20.0}), LinearRegression(), "x").predict(make_history(1))


def test_unknown_target_is_rejected():
    with pytest.raises(ValueError):
        MLForecastModel(make_history(1), pd.Series({"A": 20.0}), LinearRegression(), "x", target="autre").fit(
            add_target(make_history(1), 20, 1))
