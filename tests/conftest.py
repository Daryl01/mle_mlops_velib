from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

FIXTURES = Path(__file__).parent / "fixtures"
BASE_URL = "https://example.test/Velib_Metropole"


def load_real(name: str) -> dict[str, Any]:
    return json.loads((FIXTURES / "real" / name).read_text(encoding="utf-8"))


def make_station(station_id: int = 1, bikes: int = 5, docks: int = 10, **overrides) -> dict[str, Any]:
    st = {
        "station_id": station_id,
        "stationCode": str(station_id),
        "num_bikes_available": bikes,
        "num_bikes_available_types": [{"mechanical": bikes - 1 if bikes else 0}, {"ebike": 1 if bikes else 0}],
        "num_docks_available": docks,
        "is_installed": 1,
        "is_renting": 1,
        "is_returning": 1,
        "last_reported": 1796295499,
    }
    st.update(overrides)
    return st


def make_status_payload(ts: int = 1796296721, stations: list[dict] | None = None) -> dict[str, Any]:
    """Payload SYNTHÉTIQUE au format observé du flux Vélib'."""
    return {
        "_fixture": "SYNTHETIC",
        "lastUpdatedOther": ts,
        "ttl": 3600,
        "data": {"stations": stations if stations is not None else [make_station(1), make_station(2)]},
    }


def make_info_payload(ts: int = 1796296721, capacity: int = 20) -> dict[str, Any]:
    return {
        "_fixture": "SYNTHETIC",
        "lastUpdatedOther": ts,
        "ttl": 3600,
        "data": {
            "stations": [
                {"station_id": 1, "stationCode": "1", "name": "Station A", "lat": 48.86, "lon": 2.35, "capacity": capacity},
                {"station_id": 2, "stationCode": "2", "name": "Station B", "lat": 48.87, "lon": 2.36, "capacity": 15},
            ]
        },
    }


class FakeClock:
    def __init__(self, start: datetime | None = None) -> None:
        self.current = start or datetime(2026, 12, 3, 11, 20, 0, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        return self.current


class Responder:
    """Transport httpx simulé : renvoie une suite de réponses (ou d'exceptions) par flux."""

    def __init__(self, script: dict[str, list[Any]]) -> None:
        self.script = {k: list(v) for k, v in script.items()}
        self.calls: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        feed = request.url.path.rsplit("/", 1)[-1].removesuffix(".json")
        self.calls.append(feed)
        queue = self.script[feed]
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        if isinstance(item, httpx.Response):
            return item
        if isinstance(item, (bytes, str)):
            return httpx.Response(200, content=item if isinstance(item, bytes) else item.encode())
        return httpx.Response(200, json=item)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()
