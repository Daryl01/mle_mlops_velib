"""Baselines du niveau 1 : persistance et moyenne historique (même jour de semaine, même heure).

Entrée commune : un tableau issu de `src.features.build_features.add_target` puis `add_calendar`
(colonnes station_id, bikes, docks, target_ts, hour, weekday, day_type).

Sortie commune : pred_bikes, pred_docks (nombres attendus) et p_bike, p_dock (probabilité d'au moins un vélo,
d'au moins une bornette libre).
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd


class PersistenceBaseline:
    """L'état dans 20 min est l'état actuel."""

    name = "persistance"

    def fit(self, train: pd.DataFrame) -> "PersistenceBaseline":
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame({
            "pred_bikes": df["bikes"].astype(float),
            "pred_docks": df["docks"].astype(float),
            "p_bike": (df["bikes"] >= 1).astype(float),
            "p_dock": (df["docks"] >= 1).astype(float),
        }, index=df.index)


class HistoricalMeanBaseline:
    """Moyenne observée sur l'entraînement, par station et par case de calendrier de l'instant visé.

    `keys` = ("weekday", "hour") : même jour de semaine, même heure (baseline du sujet).
    `keys` = ("day_type", "hour") : semaine ou week-end, même heure (variante, plus d'observations par case).
    Si une case n'a jamais été observée pour une station, on utilise la moyenne de la station, puis celle du réseau.
    """

    def __init__(self, keys: Sequence[str] = ("weekday", "hour")):
        self.keys = list(keys)
        self.name = "moyenne historique (" + ", ".join(self.keys) + ")"
        self.table_: pd.DataFrame | None = None
        self.station_: pd.DataFrame | None = None
        self.global_: pd.Series | None = None

    @staticmethod
    def _summary(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
        tmp = df.assign(has_bike=(df["target_bikes"] >= 1).astype(float),
                        has_dock=(df["target_docks"] >= 1).astype(float))
        return tmp.groupby(by)[["target_bikes", "target_docks", "has_bike", "has_dock"]].mean()

    def fit(self, train: pd.DataFrame) -> "HistoricalMeanBaseline":
        # On apprend sur l'état observé à l'instant visé (target_*), rangé selon le calendrier de cet instant.
        self.table_ = self._summary(train, ["station_id", *self.keys])
        self.station_ = self._summary(train, ["station_id"])
        self.global_ = self._summary(train.assign(_all=0), ["_all"]).iloc[0]
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.table_ is None:
            raise RuntimeError("appeler fit() avant predict()")
        cols = ["target_bikes", "target_docks", "has_bike", "has_dock"]
        res = df[["station_id", *self.keys]].join(self.table_, on=["station_id", *self.keys])
        fallback = df[["station_id"]].join(self.station_, on="station_id")
        for c in cols:
            res[c] = res[c].fillna(fallback[c]).fillna(self.global_[c])
        return pd.DataFrame({
            "pred_bikes": res["target_bikes"],
            "pred_docks": res["target_docks"],
            "p_bike": res["has_bike"],
            "p_dock": res["has_dock"],
        }, index=df.index)
