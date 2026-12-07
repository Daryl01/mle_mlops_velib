"""Test de bout en bout de l'entraînement suivi par MLflow, sur une petite archive SYNTHÉTIQUE, dans un dossier temporaire."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")

from src.models.train_model import load_params, run  # noqa: E402


def write_fake_project(root):
    # archive SYNTHÉTIQUE : 2 stations, un relevé toutes les 10 min pendant 6 jours, cycle d'un jour
    ts = pd.date_range("2025-09-01", periods=6 * 144, freq="10min", tz="UTC")
    rows = []
    for sid, cap in [("1", 20), ("2", 30)]:
        bikes = np.round(cap / 2 + cap / 2 * np.sin(2 * np.pi * np.arange(len(ts)) / 144)).astype(int)
        rows.append(pd.DataFrame({"station_id": sid, "commit_at": ts, "bikes": bikes, "stands": cap - bikes}))
    archive = pd.concat(rows, ignore_index=True)
    archive["station_id"] = archive["station_id"].astype("string")
    (root / "data").mkdir()
    archive.to_parquet(root / "data/archive.parquet")
    pd.DataFrame({"station_id": ["1", "2"], "groupe": ["a", "b"], "capacite": [20.0, 30.0]}).to_csv(
        root / "stations.csv", index=False)
    (root / "params.yaml").write_text("""
data: {archive: data/archive.parquet, stations: stations.csv, freq: 10min, horizon_min: 20, max_age_min: 30,
       test_start: "2025-09-05"}
mlflow: {tracking_uri: mlflow.db, artifacts: mlruns, experiment: test}
models:
  - {name: persistance, type: persistence}
  - {name: lineaire_variation, type: mlforecast, algo: linear, target: delta}
""", encoding="utf-8")


def test_run_logs_one_mlflow_run_per_model(tmp_path):
    write_fake_project(tmp_path)
    res = run(load_params(tmp_path / "params.yaml"), root=tmp_path)
    assert list(res.index) == ["persistance", "lineaire_variation"]
    assert float(res.loc["lineaire_variation", "test_mae_velos"]) < 1.0
    runs = mlflow.search_runs(experiment_names=["test"])
    assert len(runs) == 2
    assert (tmp_path / "mlruns").exists()
    assert set(runs["tags.n_stations"]) == {"2"}


def test_served_model_is_reloaded_from_mlflow(tmp_path):
    from src.models.predict_model import load_from_mlflow, predict_at

    write_fake_project(tmp_path)
    params = load_params(tmp_path / "params.yaml")
    res = run(params, root=tmp_path)
    served = load_from_mlflow(params, tmp_path, "lineaire_variation")
    assert served.run_id == res.loc["lineaire_variation", "run_id"]
    assert set(served.forecasters) == {"bikes", "docks"}
    states = pd.DataFrame({"station_id": "1", "ts": pd.date_range("2025-09-05", periods=200, freq="10min", tz="UTC"),
                           "bikes": 5, "docks": 15})
    out = predict_at(served, states, pd.Series({"1": 20.0}), states.ts.max())
    assert out.history_complete.all() and abs(out.predicted_bikes.iloc[0] - 5) < 1
    with pytest.raises(LookupError):
        load_from_mlflow(params, tmp_path, "inconnu")
