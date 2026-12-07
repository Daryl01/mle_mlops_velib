"""Prévision en direct à t + 20 min avec un modèle mlforecast enregistré dans MLflow.

Le modèle servi est la version du registre MLflow marquée `production` (mise en place par le réentraînement,
src/models/retrain.py) ; à défaut, le run MLflow le plus récent qui porte le nom choisi (par défaut
`lightgbm_variation`, voir params.yaml, partie `serving`). Ses deux prévisionnistes (vélos, bornettes) sont relus depuis l'artefact
`model/forecasters.joblib` écrit par src/models/train_model.py.

À un instant t, l'état de chaque station est reconstitué sur une grille de 10 min qui se termine à t, à partir des
relevés de notre collecte. Le modèle reçoit cet historique (`new_df` de mlforecast) et prévoit 2 pas plus loin : le
second pas (T = t + 20 min) n'utilise que des valeurs connues à t, comme à l'entraînement. Avec 24 h 10 min d'historique,
la prévision est identique à celle calculée pendant l'évaluation (vérifié dans les tests).
"""

from __future__ import annotations

import logging
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from mlforecast import MLForecast

from src.data.recent import RecentStates
from src.features.build_features import staleness_min, states_at
from src.models.forecast import STEP_MIN, _local_naive, to_series

DAY_STEPS = 24 * 60 // STEP_MIN   # retard le plus long du modèle : la veille à la même heure (144 pas)
MIN_HISTORY_MIN = 70              # retards de 20 à 60 min et moyenne de l'heure, calculés sur des variations
ROOT = Path(__file__).resolve().parents[2]


class HistoryError(RuntimeError):
    """Pas assez de relevés récents pour calculer les variables du modèle."""


@dataclass
class ServedModel:
    name: str
    run_id: str
    forecasters: dict[str, MLForecast]
    horizon_min: int = 20
    threshold: float = 0.5
    target: str = "delta"
    version: str | None = None       # numéro de version dans le registre MLflow, si le modèle y est inscrit


PRODUCTION_ALIAS = "production"


def resolve_run(params: dict[str, Any], root: Path, name: str | None = None) -> tuple[str, str | None]:
    """Run à servir : la version du registre MLflow marquée `production` s'il y en a une, sinon le run le plus récent
    nommé `name`. Retourne (run_id, numéro de version ou None)."""
    import mlflow
    from mlflow import MlflowClient
    from mlflow.exceptions import MlflowException

    from src.models.train_model import setup_mlflow

    exp_id = setup_mlflow(params, root)
    registered = params.get("retrain", {}).get("registered_model")
    if registered:
        try:
            v = MlflowClient().get_model_version_by_alias(registered, PRODUCTION_ALIAS)
            return v.run_id, str(v.version)
        except MlflowException:
            pass                         # registre vide : premier démarrage, avant tout réentraînement
    name = name or params.get("serving", {}).get("model", "lightgbm_variation")
    runs = mlflow.search_runs(experiment_ids=[exp_id], order_by=["attributes.start_time DESC"],
                              filter_string=f"tags.mlflow.runName = '{name}' and attributes.status = 'FINISHED'")
    if runs.empty:
        raise LookupError(f"aucun run MLflow terminé nommé {name} : lancer dvc repro ou train_model")
    return runs.run_id.iloc[0], None


def artifact_path(params: dict[str, Any], root: Path, run_id: str) -> Path:
    """Emplacement du modèle d'un run. La base garde le chemin absolu du poste qui a entraîné ; dans un conteneur, le
    même dossier `mlruns` est monté ailleurs : on lit donc toujours sous root / mlruns / <run_id>."""
    return root / params["mlflow"]["artifacts"] / run_id / "artifacts" / "model" / "forecasters.joblib"


def load_run(params: dict[str, Any], root: Path, run_id: str, version: str | None = None) -> ServedModel:
    """Relit les prévisionnistes d'un run MLflow (le nom du modèle et sa cible sont dans les paramètres du run)."""
    import mlflow

    run = mlflow.get_run(run_id)
    path = artifact_path(params, root, run_id)
    if not path.is_file():
        path = Path(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="model/forecasters.joblib"))
    p = run.data.params
    return ServedModel(name=p.get("name", run.info.run_name), run_id=run_id, forecasters=joblib.load(path),
                       horizon_min=int(params["data"]["horizon_min"]), threshold=float(params.get("threshold", 0.5)),
                       target=p.get("target", "level"), version=version)


def load_from_mlflow(params: dict[str, Any], root: Path, name: str | None = None) -> ServedModel:
    """Modèle à servir (version `production` du registre, sinon run le plus récent nommé `name`)."""
    run_id, version = resolve_run(params, root, name)
    return load_run(params, root, run_id, version)


def history_window(at: pd.Timestamp) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Période de relevés à lire pour prévoir depuis `at` (24 h 10 de grille, plus une marge pour l'état initial)."""
    t = at.floor("min")
    return t - pd.Timedelta(minutes=DAY_STEPS * STEP_MIN) - pd.Timedelta(hours=1), t


def predict_at(model: ServedModel, changes: pd.DataFrame, capacity: pd.Series, at: pd.Timestamp,
               max_age_min: float = 30) -> pd.DataFrame:
    """Prévision pour chaque station de `capacity` à T = t + horizon, avec t = `at` arrondi à la minute (UTC).

    `changes` : relevés (station_id, ts, bikes, docks), par exemple RecentStates.states(*history_window(at)).
    Une ligne par station, avec des indicateurs de qualité : âge du dernier relevé à t, durée d'historique frais
    utilisée, historique complet ou non (sans la veille, le retard de 24 h manque et la prévision est moins sûre).
    """
    t = at.tz_convert("UTC").floor("min")
    steps = model.horizon_min // STEP_MIN
    # mlforecast calcule aussi le pas intermédiaire (t + 10 min) : son retard de 24 h remonte à t - 24 h 10
    grid = pd.date_range(end=t, periods=DAY_STEPS + steps, freq=f"{STEP_MIN}min")
    snapshots = pd.DatetimeIndex(changes["ts"].unique())
    if snapshots.empty or snapshots.min() > t:
        raise HistoryError(f"aucun relevé de la collecte avant {t.isoformat()}")
    age = staleness_min(grid, snapshots)
    fresh = age.le(max_age_min).to_numpy()
    # historique utilisable : les derniers points frais consécutifs de la grille (un trou de collecte l'interrompt)
    n_fresh = 0
    for ok in fresh[::-1]:
        if not ok:
            break
        n_fresh += 1
    if (n_fresh - 1) * STEP_MIN < MIN_HISTORY_MIN:
        raise HistoryError(f"historique frais insuffisant à {t.isoformat()} : {max(n_fresh - 1, 0) * STEP_MIN} min "
                           f"(au moins {MIN_HISTORY_MIN} min de relevés sans trou de plus de {max_age_min:g} min)")
    used = grid[-n_fresh:]
    states = states_at(changes, used, capacity.index.astype(str))
    target = t + pd.Timedelta(minutes=model.horizon_min)
    out = states[states.ts == t].set_index("station_id")[["bikes", "docks"]].rename(
        columns={"bikes": "current_bikes", "docks": "current_docks"})
    for value in ["bikes", "docks"]:
        fc = model.forecasters[value]
        try:
            with warnings.catch_warnings():  # retard de 24 h manquant : déjà signalé par history_complete
                warnings.simplefilter("ignore", UserWarning)
                fcst = fc.predict(h=steps, new_df=to_series(states, value, capacity))
        except ValueError as exc:       # par exemple une régression linéaire face au retard de 24 h manquant
            raise HistoryError(f"le modèle {model.name} ne peut pas prévoir avec {(n_fresh - 1) * STEP_MIN} min "
                               f"d'historique : {exc}") from exc
        at_target = fcst[fcst["ds"] == _local_naive(pd.Series([target])).iloc[0]].set_index("unique_id")
        out[f"predicted_{value}"] = at_target[model.name].clip(lower=0).reindex(out.index)
    out["bike_available"] = out["predicted_bikes"] >= model.threshold
    out["dock_available"] = out["predicted_docks"] >= model.threshold
    out.insert(0, "at", t)
    out.insert(1, "target_time", target)
    out["data_age_min"] = round(float(age.iloc[-1]), 1)
    out["history_hours"] = round(min(n_fresh - 1, DAY_STEPS) * STEP_MIN / 60, 2)
    out["history_complete"] = bool(n_fresh == len(grid))
    out.index.name = "station_id"
    return out.reset_index()


@dataclass
class Service:
    """Ce dont l'API a besoin : le modèle, les stations servies et l'accès aux relevés de la collecte."""

    model: ServedModel
    stations: pd.DataFrame          # index station_id ; colonnes nom, groupe, capacite, lat, lon
    recent: RecentStates
    max_age_min: float = 30
    params: dict[str, Any] | None = None   # si fourni : le modèle en production est revérifié régulièrement
    root: Path = ROOT
    reload_every_s: float = 300
    _checked: float = field(default=0.0, repr=False)

    def maybe_reload(self) -> bool:
        """Recharge le modèle si une autre version a été mise en production (vérifié toutes les 5 min au plus)."""
        if self.params is None or time.monotonic() - self._checked < self.reload_every_s:
            return False
        self._checked = time.monotonic()
        try:
            run_id, version = resolve_run(self.params, self.root, self.model.name)
            if run_id == self.model.run_id:
                return False
            self.model = load_run(self.params, self.root, run_id, version)
        except Exception as exc:          # registre momentanément illisible : on garde le modèle en place
            logging.getLogger("velib.serving").warning("model_reload_failed: %s", exc)
            return False
        logging.getLogger("velib.serving").info("model_reloaded: %s version %s", run_id, version)
        return True

    def predict(self, at: pd.Timestamp | None) -> pd.DataFrame:
        self.maybe_reload()
        if at is None:
            at = self.recent.latest_time()
            if at is None:
                raise HistoryError("la collecte est vide : lancer python -m src.data.make_dataset")
        changes = self.recent.states(*history_window(at))
        return predict_at(self.model, changes, self.stations["capacite"], at, self.max_age_min)


def build_service(root: Path = ROOT) -> Service:
    """Service par défaut : params.yaml, liste des stations, collecte (VELIB_DATA_DIR) et modèle MLflow."""
    from src.models.train_model import load_params

    params = load_params(root / "params.yaml")
    serving = params.get("serving", {})
    stations = pd.read_csv(root / params["data"]["stations"], dtype={"station_id": str}).set_index("station_id")
    data_dir = Path(os.environ.get("VELIB_DATA_DIR") or root / serving.get("data_dir", "data"))
    model = load_from_mlflow(params, root, os.environ.get("VELIB_MODEL_NAME") or serving.get("model"))
    return Service(model=model, stations=stations, recent=RecentStates(data_dir, stations.index),
                   max_age_min=float(params["data"].get("max_age_min", 30)), params=params, root=root,
                   _checked=time.monotonic())
