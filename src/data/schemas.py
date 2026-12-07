"""Validation et normalisation des flux Vélib' (voir references/data_contract.md).

Règle : une ligne invalide est rejetée **et journalisée** (jamais supprimée en silence) ;
une enveloppe invalide fait échouer tout le snapshot.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, ValidationError, field_validator

SCHEMA_VERSION = "0.1"
SOURCE = "velib_metropole_gbfs"

NonNegInt = Annotated[StrictInt, Field(ge=0)]


class SnapshotError(ValueError):
    """Le snapshot entier est inexploitable (enveloppe absente ou invalide)."""


def _flag(value: Any) -> bool:
    """Accepte 0/1 ou true/false, rejette tout le reste."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"indicateur attendu dans {{0, 1, true, false}}, reçu {value!r}")


def _epoch_to_utc(value: int | None) -> datetime | None:
    if value is None:
        return None
    return datetime.fromtimestamp(int(value), tz=timezone.utc)


class StationStatusIn(BaseModel):
    """Une station telle que publiée dans station_status.json (forme snake_case uniquement)."""

    model_config = ConfigDict(extra="ignore")

    station_id: StrictInt | str
    stationCode: str | None = None
    num_bikes_available: NonNegInt
    num_docks_available: NonNegInt
    # Volontairement tolérant : un détail par type mal formé donne des valeurs nulles, pas un rejet.
    num_bikes_available_types: list[Any] | None = None
    is_installed: StrictBool | StrictInt
    is_renting: StrictBool | StrictInt
    is_returning: StrictBool | StrictInt
    last_reported: StrictInt | None = None

    @field_validator("station_id")
    @classmethod
    def _station_id_not_empty(cls, v: int | str) -> int | str:
        if isinstance(v, str) and not v.strip():
            raise ValueError("station_id vide")
        return v

    @field_validator("is_installed", "is_renting", "is_returning")
    @classmethod
    def _check_flag(cls, v: Any) -> bool:
        return _flag(v)

    def bikes_by_type(self) -> tuple[int | None, int | None]:
        """Extrait (mechanical, ebike) de la liste [{"mechanical": n}, {"ebike": m}]."""
        mechanical = ebike = None
        for item in self.num_bikes_available_types or []:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("mechanical"), int) and not isinstance(item.get("mechanical"), bool):
                mechanical = item["mechanical"]
            if isinstance(item.get("ebike"), int) and not isinstance(item.get("ebike"), bool):
                ebike = item["ebike"]
        return mechanical, ebike


class StationInformationIn(BaseModel):
    model_config = ConfigDict(extra="ignore")

    station_id: StrictInt | str
    stationCode: str | None = None
    name: str
    lat: float
    lon: float
    capacity: NonNegInt | None = None


@dataclass
class NormalizedSnapshot:
    feed: str
    source_ts: int
    collected_at: datetime
    rows: list[dict[str, Any]] = field(default_factory=list)
    rejects: list[dict[str, Any]] = field(default_factory=list)
    n_input: int = 0

    @property
    def source_last_updated_utc(self) -> datetime:
        return datetime.fromtimestamp(self.source_ts, tz=timezone.utc)


def _envelope(payload: Any) -> tuple[int, list[Any]]:
    if not isinstance(payload, dict):
        raise SnapshotError("la réponse n'est pas un objet JSON")
    ts = payload.get("lastUpdatedOther", payload.get("last_updated"))
    if not isinstance(ts, int) or isinstance(ts, bool) or ts <= 0:
        raise SnapshotError(f"horodatage lastUpdatedOther absent ou invalide : {ts!r}")
    data = payload.get("data")
    stations = data.get("stations") if isinstance(data, dict) else None
    if not isinstance(stations, list):
        raise SnapshotError("champ data.stations absent ou non liste")
    return ts, stations


def _reject(raw: Any, exc: ValidationError) -> dict[str, Any]:
    return {
        "station_id": raw.get("station_id") if isinstance(raw, dict) else None,
        "errors": [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()],
        "raw": raw,
    }


def normalize_station_status(payload: Any, collected_at: datetime) -> NormalizedSnapshot:
    source_ts, stations = _envelope(payload)
    snap = NormalizedSnapshot("station_status", source_ts, collected_at, n_input=len(stations))
    source_dt = snap.source_last_updated_utc
    for raw in stations:
        try:
            s = StationStatusIn.model_validate(raw)
        except ValidationError as exc:
            snap.rejects.append(_reject(raw, exc))
            continue
        mechanical, ebike = s.bikes_by_type()
        snap.rows.append(
            {
                "station_id": str(s.station_id),
                "station_code": s.stationCode,
                "source_last_updated_utc": source_dt,
                "collected_at_utc": collected_at,
                "last_reported_utc": _epoch_to_utc(s.last_reported),
                "num_bikes_available": s.num_bikes_available,
                "num_bikes_mechanical": mechanical,
                "num_bikes_ebike": ebike,
                "num_docks_available": s.num_docks_available,
                "is_installed": s.is_installed,
                "is_renting": s.is_renting,
                "is_returning": s.is_returning,
                "schema_version": SCHEMA_VERSION,
                "source": SOURCE,
            }
        )
    return snap


def normalize_station_information(payload: Any, collected_at: datetime) -> NormalizedSnapshot:
    source_ts, stations = _envelope(payload)
    snap = NormalizedSnapshot("station_information", source_ts, collected_at, n_input=len(stations))
    valid_from = snap.source_last_updated_utc
    for raw in stations:
        try:
            s = StationInformationIn.model_validate(raw)
        except ValidationError as exc:
            snap.rejects.append(_reject(raw, exc))
            continue
        snap.rows.append(
            {
                "station_id": str(s.station_id),
                "station_code": s.stationCode,
                "name": s.name,
                "lat": s.lat,
                "lon": s.lon,
                "capacity": s.capacity,
                "valid_from_utc": valid_from,
                "collected_at_utc": collected_at,
                "schema_version": SCHEMA_VERSION,
                "source": SOURCE,
            }
        )
    return snap
