"""Lecture des relevés récents de notre collecte (couche interim), pour servir les prévisions en direct.

Chaque relevé est un fichier `interim/station_status/date=AAAA-MM-JJ/station_status_<epoch>.parquet` (voir
references/data_contract.md). L'époque du nom de fichier est l'instant de publication de Vélib' : on choisit les
fichiers d'une période sans les ouvrir. Les fichiers déjà lus sont gardés en mémoire (quelques lignes chacun, filtrées
sur les stations servies) : une nouvelle requête ne lit que les relevés arrivés depuis.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

from src.features.build_features import collection_to_states

FEED = "station_status"
COLUMNS = ["station_id", "source_last_updated_utc", "num_bikes_available", "num_docks_available"]
_EPOCH = re.compile(rf"{FEED}_(\d+)\.parquet$")


class RecentStates:
    """Relevés de la collecte pour une liste de stations, lus à la demande sur une période donnée."""

    def __init__(self, data_dir: str | Path, stations: Iterable[str]):
        self.data_dir = Path(data_dir)
        self.root = self.data_dir / "interim" / FEED
        self.stations = [str(s) for s in stations]
        self._cache: dict[Path, pd.DataFrame] = {}

    def _files(self, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None) -> list[tuple[int, Path]]:
        if not self.root.is_dir():
            return []
        days = sorted(p for p in self.root.glob("date=*") if p.is_dir())
        if start is not None:
            days = [p for p in days if p.name[5:] >= start.strftime("%Y-%m-%d")]
        if end is not None:
            days = [p for p in days if p.name[5:] <= end.strftime("%Y-%m-%d")]
        lo = None if start is None else start.timestamp()
        hi = None if end is None else end.timestamp()
        out = []
        for day in days:
            for f in day.glob(f"{FEED}_*.parquet"):
                m = _EPOCH.search(f.name)
                if not m:
                    continue
                epoch = int(m.group(1))
                if (lo is None or epoch >= lo) and (hi is None or epoch <= hi):
                    out.append((epoch, f))
        return sorted(out)

    def latest_time(self) -> pd.Timestamp | None:
        """Instant de publication du relevé le plus récent (UTC), ou None si la collecte est vide."""
        if not self.root.is_dir():
            return None
        days = sorted(p for p in self.root.glob("date=*") if p.is_dir())
        for day in reversed(days):
            epochs = [int(m.group(1)) for f in day.glob(f"{FEED}_*.parquet") if (m := _EPOCH.search(f.name))]
            if epochs:
                return pd.Timestamp(max(epochs), unit="s", tz="UTC")
        return None

    def states(self, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """États (station_id, ts, bikes, docks) publiés entre `start` et `end` (UTC), au format de build_features."""
        files = [f for _, f in self._files(start, end)]
        new = [f for f in files if f not in self._cache]
        if new:
            table = ds.dataset([str(f) for f in new], format="parquet").to_table(
                columns=COLUMNS + ["__filename"], filter=pc.field("station_id").isin(self.stations))
            df = table.to_pandas()
            # les lignes sont rangées par fichier d'origine pour ne relire aucun fichier à la requête suivante
            groups = {Path(name).name: g.drop(columns="__filename") for name, g in df.groupby("__filename")}
            for f in new:
                self._cache[f] = groups.get(f.name, df.iloc[0:0].drop(columns="__filename"))
        parts = [self._cache[f] for f in files]
        if not parts:
            return pd.DataFrame({"station_id": pd.Series(dtype=str), "ts": pd.Series(dtype="datetime64[ns, UTC]"),
                                 "bikes": pd.Series(dtype="int64"), "docks": pd.Series(dtype="int64")})
        return collection_to_states(pd.concat(parts, ignore_index=True))
