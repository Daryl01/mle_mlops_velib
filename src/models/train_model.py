"""Entraînement et évaluation suivis par MLflow.

Usage, depuis la racine du dépôt :
    python -m src.models.train_model                      # tous les modèles de params.yaml
    python -m src.models.train_model --only persistance   # un seul modèle

Chaque modèle donne un "run" MLflow : paramètres, empreinte des données, métriques sur le test et sur les seuls
changements de disponibilité, et, pour les modèles mlforecast, le modèle enregistré comme artefact.
Tout reste en local : base SQLite (mlflow.db) et dossier d'artefacts (mlruns), hors Git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
import yaml

from src.features.build_features import TZ, archive_to_changes, make_grid_dataset
from src.models.baselines import HistoricalMeanBaseline, PersistenceBaseline
from src.models.evaluate import changed_mask, evaluate
from src.models.forecast import MLForecastModel

ROOT = Path(__file__).resolve().parents[2]


def load_params(path: str | Path = ROOT / "params.yaml") -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def setup_mlflow(params: dict[str, Any], root: Path = ROOT, experiment: str | None = None) -> str:
    """Base SQLite et dossier d'artefacts locaux ; crée l'expérience si besoin. Retourne son identifiant."""
    cfg = params["mlflow"]
    experiment = experiment or cfg["experiment"]
    mlflow.set_tracking_uri("sqlite:///" + (root / cfg["tracking_uri"]).resolve().as_posix())
    exp = mlflow.get_experiment_by_name(experiment)
    if exp is None:
        exp_id = mlflow.create_experiment(experiment, artifact_location=(root / cfg["artifacts"]).resolve().as_uri())
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def prepare(params: dict[str, Any], root: Path = ROOT) -> dict[str, Any]:
    """Charge l'archive et la sélection de stations, construit la grille et le découpage apprentissage / test."""
    d = params["data"]
    archive_path, stations_path = root / d["archive"], root / d["stations"]
    selection = pd.read_csv(stations_path, dtype={"station_id": str}).set_index("station_id")
    raw = pd.read_parquet(archive_path)
    ids = raw.dropna(subset=["station_id"])
    dup_ids = set(ids.station_id[ids.duplicated(["station_id", "commit_at"])])
    changes = archive_to_changes(raw, exclude_ids=dup_ids)
    history, data = make_grid_dataset(changes, selection.index, d["freq"], d["horizon_min"], d["max_age_min"])
    test_start = pd.Timestamp(d["test_start"], tz=TZ)
    train = data[(data.target_ts < test_start) & data.fresh]
    test = data[(data.ts >= test_start) & data.fresh]
    info = {
        "archive_sha256": file_sha256(archive_path),
        "stations_sha256": file_sha256(stations_path),
        "n_stations": len(selection),
        "n_train": len(train),
        "n_test": len(test),
        "n_test_changes": int(changed_mask(test).sum()),
    }
    return {"selection": selection, "history": history, "train": train, "test": test, "info": info}


def make_estimator(spec: dict[str, Any]):
    """Estimateur scikit-learn d'un modèle mlforecast de params.yaml."""
    algo_params = spec.get("algo_params", {})
    if spec["algo"] == "linear":
        from sklearn.linear_model import LinearRegression
        return LinearRegression(**algo_params)
    if spec["algo"] == "lightgbm":
        from lightgbm import LGBMRegressor
        return LGBMRegressor(verbose=-1, **algo_params)
    raise ValueError(f"algorithme inconnu : {spec['algo']}")


def build_model(spec: dict[str, Any], history: pd.DataFrame, capacity: pd.Series, horizon_min: int):
    kind = spec["type"]
    if kind == "persistence":
        return PersistenceBaseline()
    if kind == "historical_mean":
        return HistoricalMeanBaseline(spec.get("keys", ["weekday", "hour"]))
    if kind == "mlforecast":
        return MLForecastModel(history, capacity, make_estimator(spec), spec["name"], horizon_min,
                               spec.get("target", "level"))
    raise ValueError(f"type de modèle inconnu : {kind}")


def _flat(spec: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in spec.items():
        if isinstance(v, dict):
            out.update({f"{k}.{kk}": vv for kk, vv in v.items()})
        else:
            out[k] = ",".join(map(str, v)) if isinstance(v, list) else v
    return out


def run(params: dict[str, Any], only: list[str] | None = None, root: Path = ROOT) -> pd.DataFrame:
    """Entraîne et évalue chaque modèle de `params`, un run MLflow par modèle. Retourne le tableau des métriques."""
    setup_mlflow(params, root)
    prep = prepare(params, root)
    train, test, info = prep["train"], prep["test"], prep["info"]
    changed = test[changed_mask(test)]
    threshold = params.get("threshold", 0.5)
    rows = {}
    for spec in params["models"]:
        if only and spec["name"] not in only:
            continue
        model = build_model(spec, prep["history"], prep["selection"].capacite, params["data"]["horizon_min"])
        with mlflow.start_run(run_name=spec["name"]) as active:
            mlflow.log_params({**_flat(spec), **{f"data.{k}": v for k, v in params["data"].items()},
                               "threshold": threshold})
            mlflow.set_tags({k: str(v) for k, v in info.items()})
            model.fit(train)
            metrics = {}
            for prefix, part in [("test", test), ("chg", changed)]:
                scores = evaluate(part, model.predict(part), threshold)
                metrics.update({f"{prefix}_{k}": float(v) for k, v in scores.items()})
            mlflow.log_metrics(metrics)
            if isinstance(model, MLForecastModel):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "forecasters.joblib"
                    joblib.dump(model.forecasters_, path)
                    mlflow.log_artifact(str(path), artifact_path="model")
            rows[spec["name"]] = {"run_id": active.info.run_id, **metrics}
    return pd.DataFrame(rows).T


def write_metrics(res: pd.DataFrame, path: Path) -> None:
    """Métriques par modèle au format JSON (les valeurs non définies deviennent null)."""
    out = {name: {k: (None if isinstance(v, float) and math.isnan(v) else v)
                  for k, v in row.items() if k != "run_id"}
           for name, row in res.drop(columns="run_id").astype(float).round(4).iterrows()}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--params", default=str(ROOT / "params.yaml"))
    parser.add_argument("--only", nargs="*", help="noms des modèles à lancer (par défaut : tous)")
    parser.add_argument("--metrics-out", help="fichier JSON des métriques (suivi par DVC)")
    args = parser.parse_args()
    res = run(load_params(args.params), args.only)
    if args.metrics_out:
        write_metrics(res, Path(args.metrics_out))
    cols = ["test_mae_velos", "test_velo_rappel_indispo", "test_bornette_rappel_indispo", "chg_mae_velos"]
    print(res[cols].astype(float).round(3).to_string())


if __name__ == "__main__":
    main()
