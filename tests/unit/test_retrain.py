"""Réentraînement automatique, sur une archive et une collecte SYNTHÉTIQUES, dans un dossier temporaire."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

mlflow = pytest.importorskip("mlflow")

from src.data.recent import RecentStates  # noqa: E402
from src.models.predict_model import Service, load_from_mlflow  # noqa: E402
from src.models.retrain import collection_segments, retrain, seconds_to_daily, set_production  # noqa: E402
from src.models.train_model import load_params, run  # noqa: E402
from tests.unit.test_predict_model import write_snapshots  # noqa: E402
from tests.unit.test_train_model import write_fake_project  # noqa: E402

PARAMS = """
data: {archive: data/archive.parquet, stations: stations.csv, freq: 10min, horizon_min: 20, max_age_min: 30,
       test_start: "2025-09-05"}
mlflow: {tracking_uri: mlflow.db, artifacts: mlruns, experiment: test}
serving: {model: lightgbm_variation, data_dir: data}
retrain: {experiment: test-reentrainement, registered_model: velib-test, holdout_h: 24, min_holdout_rows: 100}
models:
  - {name: lightgbm_variation, type: mlforecast, algo: lightgbm, target: delta,
     algo_params: {n_estimators: 30, min_child_samples: 5, random_state: 0}}
"""


def collection(days: float = 3, gap: tuple[str, str] | None = ("2026-12-01 12:00", "2026-12-01 13:00")) -> pd.DataFrame:
    """Collecte SYNTHÉTIQUE : un relevé toutes les 10 min, même cycle d'un jour que l'archive, avec un trou d'une heure."""
    ts = pd.date_range("2026-12-01", periods=int(days * 144), freq="10min", tz="UTC")
    if gap:
        ts = ts[(ts < pd.Timestamp(gap[0], tz="UTC")) | (ts >= pd.Timestamp(gap[1], tz="UTC"))]
    frames = []
    for sid, cap in [("1", 20), ("2", 30)]:
        phase = ((ts - ts[0]) / pd.Timedelta(minutes=10)).astype(int) % 144
        bikes = np.round(cap / 2 + cap / 2 * np.sin(2 * np.pi * phase / 144)).astype(int)
        frames.append(pd.DataFrame({"station_id": sid, "ts": ts, "bikes": bikes, "docks": cap - bikes}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp("reentrainement")
    write_fake_project(root)
    (root / "params.yaml").write_text(PARAMS, encoding="utf-8")
    params = load_params(root / "params.yaml")
    run(params, root=root)                           # modèle de départ, appris sur l'archive
    write_snapshots(root / "data", collection())
    res = retrain(params, root=root, data_dir=root / "data")
    return root, params, res


def test_gap_splits_the_collection_into_segments():
    ch = collection(days=1)
    seg = collection_segments(ch, ["1", "2"], "10min", 30)
    # trou de 12:00 à 13:00 : les instants de 12:30 et 12:40 sont trop anciens, deux périodes
    assert seg["segment"].nunique() == 2
    second = seg[seg.ts >= pd.Timestamp("2026-12-01 13:00", tz="UTC")]
    assert (second.segment_start == pd.Timestamp("2026-12-01 13:00", tz="UTC")).all()


def test_first_pass_registers_the_archive_model_then_decides(project):
    root, params, res = project
    client = mlflow.MlflowClient()
    v1 = client.get_model_version("velib-test", "1")
    archive_run = mlflow.search_runs(experiment_names=["test"]).run_id.iloc[0]
    assert v1.run_id == archive_run and res["production_avant"] == "1"
    assert res["decision"] in {"promu", "garde"} and res["run_id"]
    scores = res["scores"]
    assert set(scores.index) == {"candidat", "production", "persistance"}
    assert (scores["n"] >= 100).all() and (scores["n"] == scores["n"].iloc[0]).all()   # mêmes lignes pour les trois
    prod = client.get_model_version_by_alias("velib-test", "production")
    assert str(prod.version) == (res["version"] if res["decision"] == "promu" else "1")
    runs = mlflow.search_runs(experiment_names=["test-reentrainement"])
    assert len(runs) == 1 and runs["tags.decision"].iloc[0] == res["decision"]
    assert (root / "mlruns" / res["run_id"] / "artifacts" / "model" / "forecasters.joblib").is_file()


def test_short_holdout_is_refused(project):
    root, params, _ = project
    strict = {**params, "retrain": {**params["retrain"], "min_holdout_rows": 10_000}}
    res = retrain(strict, root=root, data_dir=root / "data")
    assert res["decision"] == "refuse" and "trop courte" in res["raison"]


def test_rollback_and_service_reload(project):
    root, params, res = project
    if res["decision"] != "promu":
        # aucune nouvelle version : on en crée une à partir du run du candidat pour tester le changement
        client = mlflow.MlflowClient()
        mv = client.create_model_version("velib-test", source="x", run_id=res["run_id"])
        client.set_registered_model_alias("velib-test", "production", mv.version)
    served = load_from_mlflow(params, root)
    assert served.run_id == res["run_id"] and served.version != "1"
    stations = pd.DataFrame({"capacite": [20.0, 30.0]}, index=pd.Index(["1", "2"], name="station_id"))
    service = Service(model=served, stations=stations, recent=RecentStates(root / "data", ["1", "2"]),
                      params=params, root=root, reload_every_s=0)
    set_production(params, root, "1")                # retour arrière vers le modèle de départ
    assert service.maybe_reload() and service.model.version == "1" and service.model.run_id != res["run_id"]
    assert not service.maybe_reload()                # rien n'a changé depuis
    out = service.predict(pd.Timestamp("2026-12-03 20:00", tz="UTC"))
    assert len(out) == 2 and out.predicted_bikes.notna().all()


def test_daily_schedule_in_paris_time():
    now = pd.Timestamp("2026-12-07 01:00", tz="UTC")          # 02:00 à Paris
    assert seconds_to_daily("03:30", now) == 90 * 60
    assert seconds_to_daily("01:00", now) == 23 * 3600
