"""Stockage local : écritures atomiques, Parquet par snapshot, bruts gzip, journal d'erreurs, état.

Arborescence : voir references/data_contract.md §7.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

TS_S = pa.timestamp("ms", tz="UTC")  # Parquet ne stocke pas la seconde : tout en ms
TS_MS = pa.timestamp("ms", tz="UTC")

STATION_STATUS_SCHEMA = pa.schema(
    [
        pa.field("station_id", pa.string(), nullable=False),
        pa.field("station_code", pa.string()),
        pa.field("source_last_updated_utc", TS_S, nullable=False),
        pa.field("collected_at_utc", TS_MS, nullable=False),
        pa.field("last_reported_utc", TS_S),
        pa.field("num_bikes_available", pa.int16(), nullable=False),
        pa.field("num_bikes_mechanical", pa.int16()),
        pa.field("num_bikes_ebike", pa.int16()),
        pa.field("num_docks_available", pa.int16(), nullable=False),
        pa.field("is_installed", pa.bool_(), nullable=False),
        pa.field("is_renting", pa.bool_(), nullable=False),
        pa.field("is_returning", pa.bool_(), nullable=False),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
    ]
)

STATION_INFORMATION_SCHEMA = pa.schema(
    [
        pa.field("station_id", pa.string(), nullable=False),
        pa.field("station_code", pa.string()),
        pa.field("name", pa.string(), nullable=False),
        pa.field("lat", pa.float64(), nullable=False),
        pa.field("lon", pa.float64(), nullable=False),
        pa.field("capacity", pa.int16()),
        pa.field("valid_from_utc", TS_S, nullable=False),
        pa.field("collected_at_utc", TS_MS, nullable=False),
        pa.field("schema_version", pa.string(), nullable=False),
        pa.field("source", pa.string(), nullable=False),
    ]
)

SCHEMAS = {"station_status": STATION_STATUS_SCHEMA, "station_information": STATION_INFORMATION_SCHEMA}


def _day(ts: int | datetime) -> str:
    dt = ts if isinstance(ts, datetime) else datetime.fromtimestamp(ts, tz=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%d")


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Écrit dans un fichier temporaire du même dossier puis renomme (pas de fichier à moitié écrit)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


class LocalStore:
    def __init__(self, data_dir: Path) -> None:
        self.root = Path(data_dir)

    # ---------- chemins ----------
    def interim_path(self, feed: str, source_ts: int) -> Path:
        if feed == "station_information":
            return self.root / "interim" / feed / f"{feed}_{source_ts}.parquet"
        return self.root / "interim" / feed / f"date={_day(source_ts)}" / f"{feed}_{source_ts}.parquet"

    def raw_path(self, feed: str, source_ts: int) -> Path:
        return self.root / "raw" / feed / f"date={_day(source_ts)}" / f"{feed}_{source_ts}.json.gz"

    @property
    def state_path(self) -> Path:
        return self.root / "state" / "collector_state.json"

    @property
    def log_dir(self) -> Path:
        return self.root / "logs"

    # ---------- écritures ----------
    def has_snapshot(self, feed: str, source_ts: int) -> bool:
        return self.interim_path(feed, source_ts).exists()

    def write_raw(self, feed: str, source_ts: int, content: bytes) -> Path:
        path = self.raw_path(feed, source_ts)
        atomic_write_bytes(path, gzip.compress(content, compresslevel=6))
        return path

    def write_interim(self, feed: str, source_ts: int, rows: list[dict[str, Any]]) -> Path:
        table = pa.Table.from_pylist(rows, schema=SCHEMAS[feed])
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink, compression="zstd")
        path = self.interim_path(feed, source_ts)
        atomic_write_bytes(path, sink.getvalue().to_pybytes())
        return path

    def append_errors(self, records: list[dict[str, Any]], when: datetime) -> Path:
        path = self.root / "errors" / f"date={_day(when)}" / "errors.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
        return path

    def save_invalid_body(self, content: bytes, when: datetime) -> Path:
        path = self.root / "errors" / f"date={_day(when)}" / f"invalid_{when.strftime('%Y%m%dT%H%M%S%fZ')}.bin"
        atomic_write_bytes(path, content)
        return path

    # ---------- état ----------
    def load_state(self) -> dict[str, Any]:
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def save_state(self, state: dict[str, Any]) -> None:
        atomic_write_bytes(
            self.state_path, json.dumps(state, ensure_ascii=False, indent=2, default=str).encode("utf-8")
        )


def stations_fingerprint(rows: list[dict[str, Any]]) -> str:
    """Empreinte du référentiel stations (hors horodatages) pour ne stocker que les changements."""
    keys = ("station_id", "station_code", "name", "lat", "lon", "capacity")
    canon = sorted((tuple(r.get(k) for k in keys) for r in rows), key=lambda t: t[0])
    return hashlib.sha256(json.dumps(canon, ensure_ascii=False).encode("utf-8")).hexdigest()
