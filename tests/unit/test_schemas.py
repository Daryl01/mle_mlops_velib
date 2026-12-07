from datetime import datetime, timezone

import pytest

from tests.conftest import load_real, make_station, make_status_payload
from src.data.schemas import (
    SnapshotError,
    normalize_station_information,
    normalize_station_status,
)

COLLECTED = datetime(2026, 12, 3, 11, 19, 39, tzinfo=timezone.utc)


def test_real_station_status_sample_is_fully_accepted():
    payload = load_real("station_status_sample.json")
    snap = normalize_station_status(payload, COLLECTED)
    assert snap.rejects == []
    assert len(snap.rows) == snap.n_input == len(payload["data"]["stations"])
    assert snap.source_last_updated_utc == datetime.fromtimestamp(payload["lastUpdatedOther"], tz=timezone.utc)
    row = snap.rows[0]
    raw = payload["data"]["stations"][0]
    assert row["station_id"] == str(raw["station_id"])
    assert row["num_bikes_available"] == raw["num_bikes_available"]
    assert isinstance(row["is_installed"], bool)


def test_real_sample_bike_types_are_split():
    payload = load_real("station_status_sample.json")
    snap = normalize_station_status(payload, COLLECTED)
    for row, raw in zip(snap.rows, payload["data"]["stations"]):
        types = {k: v for d in raw["num_bikes_available_types"] for k, v in d.items()}
        assert row["num_bikes_mechanical"] == types.get("mechanical")
        assert row["num_bikes_ebike"] == types.get("ebike")


def test_real_station_information_sample():
    payload = load_real("station_information_sample.json")
    snap = normalize_station_information(payload, COLLECTED)
    assert snap.rejects == []
    assert all(isinstance(r["capacity"], int) for r in snap.rows)


def test_unchanged_stock_is_kept_not_deduplicated():
    payload = make_status_payload(stations=[make_station(1, bikes=3), make_station(2, bikes=3)])
    snap = normalize_station_status(payload, COLLECTED)
    assert len(snap.rows) == 2


@pytest.mark.parametrize(
    "bad",
    [
        {"num_bikes_available": -1},
        {"num_bikes_available": "7"},
        {"num_docks_available": None},
        {"is_renting": 2},
        {"is_installed": "1"},
        {"station_id": ""},
    ],
)
def test_invalid_rows_are_rejected_and_reported(bad):
    station = make_station(2)
    station.update(bad)
    payload = make_status_payload(stations=[make_station(1), station])
    snap = normalize_station_status(payload, COLLECTED)
    assert len(snap.rows) == 1
    assert len(snap.rejects) == 1
    assert snap.rejects[0]["errors"]
    assert snap.rejects[0]["raw"]["stationCode"] == "2"


def test_missing_station_id_is_rejected():
    station = make_station(3)
    del station["station_id"]
    snap = normalize_station_status(make_status_payload(stations=[station]), COLLECTED)
    assert snap.rows == [] and len(snap.rejects) == 1


def test_malformed_bike_types_give_nulls_not_rejection():
    snap = normalize_station_status(
        make_status_payload(stations=[make_station(1, num_bikes_available_types=["x", {"other": 1}])]),
        COLLECTED,
    )
    assert snap.rows[0]["num_bikes_mechanical"] is None
    assert snap.rows[0]["num_bikes_ebike"] is None


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"data": {"stations": []}},
        {"lastUpdatedOther": "abc", "data": {"stations": []}},
        {"lastUpdatedOther": 1796296721},
        {"lastUpdatedOther": 1796296721, "data": {"stations": "x"}},
    ],
)
def test_invalid_envelope_raises(payload):
    with pytest.raises(SnapshotError):
        normalize_station_status(payload, COLLECTED)
