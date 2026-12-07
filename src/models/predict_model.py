"""Prévision en direct à t + 20 min avec un modèle mlforecast enregistré dans MLflow.

Le modèle servi est le run MLflow le plus récent qui porte le nom choisi (par défaut `lightgbm_variation`, voir
params.yaml, partie `serving`). Ses deux prévisionnistes (vélos, bornettes) sont relus depuis l'artefact
`model/forecasters.joblib` écrit par src/models/train_model.py.

À un instant t, l'état de chaque station est reconstitué sur une grille de 10 min qui se termine à t, à partir des
relevés de notre collecte. Le modèle reçoit cet historique (`new_df` de mlforecast) et prévoit 2 pas plus loin : le
second pas (T = t + 20 min) n'utilise que des valeurs connues à t, comme à l'entraînement. Avec 24 h 10 min d'historique,
la prévision est identique à celle calculée pendant l'évaluation (vérifié dans les tests).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from mlforecast import MLForecast

from src.features.build_features import staleness_min, states_at
from src.models.forecast import STEP_MIN, _local_naive, to_series

DAY_STEPS = 24 * 60 // STEP_MIN   # retard le plus long du modèle : la veille à la même heure (144 pas)
MIN_HISTORY_MIN = 70              # retards de 20 à 60 min et moyenne de l'heure, calculés sur des variations


class HistoryError(RuntimeError):
    """Pas assez de relevés récents pour calculer les variables du modèle."""


@dataclass
class ServedModel:
    name: str
    run_id: str
    forecasters: dict[str, MLForecast]
    horizon_min: int = 20
    threshold: float = 0.5


def load_from_mlflow(params: dict[str, Any], root: Path, name: str | None = None) -> ServedModel:
    """Relit le run MLflow le plus récent nommé `name` et ses prévisionnistes."""
    import mlflow

    from src.models.train_model import setup_mlflow

    name = name or params.get("serving", {}).get("model", "lightgbm_variation")
    exp_id = setup_mlflow(params, root)
    runs = mlflow.search_runs(experiment_ids=[exp_id], order_by=["attributes.start_time DESC"],
                              filter_string=f"tags.mlflow.runName = '{name}' and attributes.status = 'FINISHED'")
    if runs.empty:
        raise LookupError(f"aucun run MLflow terminé nommé {name} : lancer dvc repro ou train_model")
    run_id = runs.run_id.iloc[0]
    # la base garde le chemin absolu du poste qui a entraîné ; dans un conteneur, on relit le même dossier `mlruns`
    # monté ailleurs : on cherche donc d'abord l'artefact sous root / mlruns / <run_id>
    local = root / params["mlflow"]["artifacts"] / run_id / "artifacts" / "model" / "forecasters.joblib"
    path = local if local.is_file() else mlflow.artifacts.download_artifacts(
        run_id=run_id, artifact_path="model/forecasters.joblib")
    return ServedModel(name=name, run_id=run_id, forecasters=joblib.load(path),
                       horizon_min=int(params["data"]["horizon_min"]), threshold=float(params.get("threshold", 0.5)))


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
