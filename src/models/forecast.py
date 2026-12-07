"""Premier modèle : prévision à t + 20 min avec mlforecast (Nixtla), sur une grille régulière de 10 min.

Principe (prévision directe) : pour prévoir l'état à l'instant T = t + 20 min, le modèle n'utilise que des valeurs
connues à t ou avant, c'est-à-dire des retards d'au moins 2 pas de 10 min. Un même modèle est appris pour toutes les
stations (modèle global) ; la capacité de la station est une variable statique.

Deux cibles possibles :
- `level` : le nombre de vélos (ou de bornettes) à T ;
- `delta` : la variation entre t et T (y(T) - y(t)) ; la prévision du nombre est alors y(t) + variation prévue.
  Les retards portent aussi sur les variations : le modèle voit la dynamique récente (variation des 20 min passées).

Interface identique aux baselines : fit(df) puis predict(df), avec df issu de add_target et add_calendar.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from mlforecast import MLForecast
from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import Differences

from src.features.build_features import TZ

FREQ = "10min"
STEP_MIN = 10


def _local_naive(ts: pd.Series) -> pd.Series:
    # mlforecast calcule l'heure et le jour à partir de ds : on lui donne l'heure de Paris
    return ts.dt.tz_convert(TZ).dt.tz_localize(None)


def to_series(states: pd.DataFrame, value: str, capacity: pd.Series) -> pd.DataFrame:
    """États sur grille régulière -> format mlforecast (unique_id, ds, y, capacite)."""
    out = pd.DataFrame({
        "unique_id": states["station_id"].astype(str),
        "ds": _local_naive(states["ts"]),
        "y": states[value].astype(float),
    })
    out["capacite"] = out["unique_id"].map(capacity).astype(float)
    return out.sort_values(["unique_id", "ds"], ignore_index=True)


def make_forecaster(models: dict[str, Any], horizon_min: int = 20, target: str = "level") -> MLForecast:
    """MLForecast avec des retards d'au moins `horizon_min` (prévision directe), un jour plus tôt, et le calendrier."""
    if target not in {"level", "delta"}:
        raise ValueError(f"cible inconnue : {target}")
    h = horizon_min // STEP_MIN
    return MLForecast(
        target_transforms=[Differences([h])] if target == "delta" else None,
        models=models,
        freq=FREQ,
        lags=[h, h + 1, h + 2, h + 4, 144],                 # 20, 30, 40 et 60 min avant T, et la veille à la même heure
        lag_transforms={h: [RollingMean(window_size=6)]},  # moyenne de l'heure qui précède t
        date_features=["hour", "dayofweek"],
    )


def predict_on_history(fc: MLForecast, name: str, series: pd.DataFrame, horizon_min: int = 20,
                       target: str = "level", dropna: bool = True) -> pd.Series:
    """Prévision à T = t + horizon pour chaque instant T de `series` (format to_series), avec un MLForecast appris.

    Les variables sont recalculées sur `series` (fc.preprocess) : seules des valeurs connues à t sont utilisées.
    Avec `dropna=False`, les instants dont un retard manque (moins de 24 h d'historique) sont gardés, comme en
    service : LightGBM sait prévoir avec une valeur manquante. Retourne une série indexée par (unique_id, ds = T en
    heure de Paris).
    """
    feats = fc.preprocess(series, static_features=["capacite"], dropna=dropna)
    index = pd.MultiIndex.from_frame(feats[["unique_id", "ds"]])
    pred = pd.Series(fc.models_[name].predict(feats[fc.ts.features_order_]), index=index)
    if target == "delta":
        # nombre prévu = nombre observé à t (= T - horizon) + variation prévue
        level = series.set_index(["unique_id", "ds"])["y"]
        t_index = pd.MultiIndex.from_arrays([feats["unique_id"], feats["ds"] - pd.Timedelta(minutes=horizon_min)])
        pred = pred + level.reindex(t_index).to_numpy()
    return pred


class MLForecastModel:
    """Deux modèles mlforecast (vélos et bornettes) appris sur l'historique jusqu'à la fin de l'apprentissage.

    `history` : états sur la grille régulière (station_id, ts, bikes, docks), apprentissage ET test : le modèle ne lit
    dans le test que des valeurs antérieures à l'instant de prévision t (retards d'au moins `horizon_min`).
    """

    def __init__(self, history: pd.DataFrame, capacity: pd.Series, model: Any, name: str, horizon_min: int = 20,
                 target: str = "level"):
        self.target = target
        self.history = history
        self.capacity = capacity
        self.model = model
        self.name = name
        self.horizon_min = horizon_min
        self.forecasters_: dict[str, MLForecast] = {}
        self._pred: pd.DataFrame | None = None

    def fit(self, train: pd.DataFrame) -> "MLForecastModel":
        end = train["target_ts"].max()
        hist = self.history[self.history["ts"] <= end]
        preds = []
        for value in ["bikes", "docks"]:
            fc = make_forecaster({self.name: self.model}, self.horizon_min, self.target)
            fc.fit(to_series(hist, value, self.capacity), static_features=["capacite"])
            self.forecasters_[value] = fc
            series = to_series(self.history, value, self.capacity)
            preds.append(predict_on_history(fc, self.name, series, self.horizon_min, self.target).rename(value))
        self._pred = pd.concat(preds, axis=1).clip(lower=0)
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self._pred is None:
            raise RuntimeError("appeler fit() avant predict()")
        key = pd.MultiIndex.from_arrays([df["station_id"].astype(str), _local_naive(df["target_ts"])])
        p = self._pred.reindex(key)
        return pd.DataFrame({
            "pred_bikes": p["bikes"].to_numpy(),
            "pred_docks": p["docks"].to_numpy(),
            # un nombre prévu d'au moins 0,5 s'arrondit à au moins 1 : station prévue disponible
            "p_bike": (p["bikes"] >= 0.5).astype(float).to_numpy(),
            "p_dock": (p["docks"] >= 0.5).astype(float).to_numpy(),
        }, index=df.index)
