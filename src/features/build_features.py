"""Construction du jeu supervisé : état des stations à chaque instant de relevé et cible à t + horizon.

Format commun (format "long") : une ligne par (station_id, ts) avec les colonnes `bikes` et `docks`.
- Archive DisPatch70 : journal de changements, l'état à un instant est la dernière ligne connue (report en avant).
- Notre collecte : un relevé complet du réseau à chaque instant, aucun report n'est nécessaire.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

TZ = "Europe/Paris"
STATE_COLUMNS = ["station_id", "ts", "bikes", "docks"]


def archive_to_changes(archive: pd.DataFrame, exclude_ids: Iterable[str] = ()) -> pd.DataFrame:
    """Archive DisPatch70 -> format long. Retire les lignes sans identifiant et les identifiants exclus."""
    df = archive[archive["station_id"].notna()]
    df = df[~df["station_id"].isin(set(exclude_ids))]
    out = pd.DataFrame({
        "station_id": df["station_id"].astype(str),
        "ts": pd.to_datetime(df["commit_at"], utc=True).astype("datetime64[ns, UTC]"),
        "bikes": df["bikes"].astype("int64"),
        "docks": df["stands"].astype("int64"),
    })
    return out.sort_values(["station_id", "ts"], ignore_index=True)


def collection_to_states(status: pd.DataFrame) -> pd.DataFrame:
    """Relevés de notre collecte (couche interim) -> format long, un instant par publication de Vélib'."""
    out = pd.DataFrame({
        "station_id": status["station_id"].astype(str),
        "ts": pd.to_datetime(status["source_last_updated_utc"], utc=True).astype("datetime64[ns, UTC]"),
        "bikes": status["num_bikes_available"].astype("int64"),
        "docks": status["num_docks_available"].astype("int64"),
    })
    out = out.drop_duplicates(["station_id", "ts"], keep="last")
    return out.sort_values(["station_id", "ts"], ignore_index=True)


def states_at(changes: pd.DataFrame, instants: pd.DatetimeIndex, stations: Iterable[str]) -> pd.DataFrame:
    """État de chaque station à chaque instant : dernière ligne connue à cet instant ou avant.

    Les instants qui précèdent la première ligne d'une station sont retirés (état inconnu).
    """
    instants = pd.DatetimeIndex(instants).sort_values().unique()
    frames = []
    for sid in stations:
        ch = changes[changes["station_id"] == sid][["ts", "bikes", "docks"]].sort_values("ts")
        if ch.empty:
            continue
        grid = pd.DataFrame({"ts": instants})
        st = pd.merge_asof(grid, ch, on="ts", direction="backward").dropna(subset=["bikes"])
        st.insert(0, "station_id", sid)
        frames.append(st)
    if not frames:
        return pd.DataFrame(columns=STATE_COLUMNS)
    out = pd.concat(frames, ignore_index=True)
    out[["bikes", "docks"]] = out[["bikes", "docks"]].astype("int64")
    return out


def add_target(states: pd.DataFrame, horizon_min: float = 20, tolerance_min: float = 8) -> pd.DataFrame:
    """Ajoute la cible : l'état observé à l'instant de relevé le plus proche de ts + horizon.

    Seuls les instants dont un relevé tombe à moins de `tolerance_min` de ts + horizon sont gardés.
    Colonnes ajoutées : target_ts (ts + horizon visé), obs_ts (instant réellement observé), target_bikes, target_docks.
    """
    horizon = pd.Timedelta(minutes=horizon_min)
    unique_ts = states["ts"].drop_duplicates().sort_values(ignore_index=True)
    instants = pd.DataFrame({"obs_ts": unique_ts})
    wanted = pd.DataFrame({"ts": unique_ts, "target_ts": unique_ts + horizon})
    match = pd.merge_asof(wanted.sort_values("target_ts"), instants, left_on="target_ts", right_on="obs_ts",
                          direction="nearest", tolerance=pd.Timedelta(minutes=tolerance_min))
    match = match.dropna(subset=["obs_ts"])
    match = match[match["obs_ts"] > match["ts"]]

    out = states.merge(match, on="ts", how="inner")
    future = states.rename(columns={"ts": "obs_ts", "bikes": "target_bikes", "docks": "target_docks"})
    out = out.merge(future, on=["station_id", "obs_ts"], how="inner")
    return out.sort_values(["station_id", "ts"], ignore_index=True)


def add_calendar(df: pd.DataFrame, column: str = "target_ts", tz: str = TZ) -> pd.DataFrame:
    """Ajoute l'heure, le jour de la semaine (0 = lundi) et le type de jour, en heure de Paris, pour `column`."""
    local = df[column].dt.tz_convert(tz)
    out = df.copy()
    out["hour"] = local.dt.hour
    out["weekday"] = local.dt.dayofweek
    out["day_type"] = np.where(out["weekday"] >= 5, "weekend", "weekday")
    return out


def regular_grid(start: pd.Timestamp, end: pd.Timestamp, freq: str = "10min") -> pd.DatetimeIndex:
    """Instants réguliers (UTC) de `start` à `end`, alignés sur `freq` (mlforecast demande une fréquence fixe)."""
    return pd.date_range(start.ceil(freq), end.floor(freq), freq=freq, tz="UTC")


def staleness_min(grid: pd.DatetimeIndex, source_instants: pd.DatetimeIndex) -> pd.Series:
    """Âge (min) du dernier relevé de la source à chaque instant de la grille.

    Sur une grille régulière, l'état est reporté depuis le dernier relevé : plus il est ancien, moins l'état est sûr.
    """
    g = pd.DataFrame({"ts": pd.DatetimeIndex(grid)})
    s = pd.DataFrame({"src": pd.DatetimeIndex(source_instants).sort_values().unique()})
    m = pd.merge_asof(g, s, left_on="ts", right_on="src", direction="backward")
    return pd.Series((m["ts"] - m["src"]).dt.total_seconds().div(60).to_numpy(), index=pd.DatetimeIndex(grid))


def make_grid_dataset(changes: pd.DataFrame, stations: Iterable[str], freq: str = "10min", horizon_min: float = 20,
                      max_age_min: float = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Grille régulière et jeu supervisé (notebook 2.3).

    Retourne (history, data) : history = états sur la grille ; data = lignes avec cible et calendrier, et une colonne
    `fresh` vraie si le dernier relevé de la source date de `max_age_min` au plus, à t comme à t + horizon.
    """
    instants = pd.DatetimeIndex(changes["ts"].drop_duplicates().sort_values())
    grid = regular_grid(instants.min(), instants.max(), freq)
    history = states_at(changes, grid, list(stations))
    age = staleness_min(grid, instants)
    data = add_calendar(add_target(history, horizon_min, tolerance_min=1))
    data["fresh"] = (data["ts"].map(age) <= max_age_min) & (data["target_ts"].map(age) <= max_age_min)
    return history, data
