import gzip
from datetime import datetime, timezone

import pyarrow.parquet as pq

from tests.conftest import load_real
from src.data.schemas import normalize_station_status
from src.data.storage import STATION_STATUS_SCHEMA, LocalStore, stations_fingerprint

COLLECTED = datetime(2026, 12, 3, 11, 19, 39, 123000, tzinfo=timezone.utc)


def test_parquet_roundtrip_keeps_contract_schema(tmp_path):
    payload = load_real("station_status_sample.json")
    snap = normalize_station_status(payload, COLLECTED)
    store = LocalStore(tmp_path)
    path = store.write_interim("station_status", snap.source_ts, snap.rows)

    assert path.parent.name == "date=2026-12-03"
    table = pq.read_table(path)
    assert table.schema.equals(STATION_STATUS_SCHEMA, check_metadata=False)
    assert table.num_rows == len(snap.rows)
    assert table.column("collected_at_utc")[0].as_py() == COLLECTED
    assert store.has_snapshot("station_status", snap.source_ts)


def test_atomic_write_leaves_no_temp_files(tmp_path):
    store = LocalStore(tmp_path)
    store.write_raw("station_status", 1796296721, b'{"a": 1}')
    files = [p.name for p in tmp_path.rglob("*") if p.is_file()]
    assert files == ["station_status_1796296721.json.gz"]
    assert gzip.decompress(next(tmp_path.rglob("*.gz")).read_bytes()) == b'{"a": 1}'


def test_state_roundtrip_and_corrupted_state(tmp_path):
    store = LocalStore(tmp_path)
    assert store.load_state() == {}
    store.save_state({"counters": {"x": 1}})
    assert store.load_state()["counters"]["x"] == 1
    store.state_path.write_text("{corrompu", encoding="utf-8")
    assert store.load_state() == {}


def test_fingerprint_ignores_order_and_timestamps():
    a = [{"station_id": "1", "name": "A", "lat": 1.0, "lon": 2.0, "capacity": 10, "collected_at_utc": 1},
         {"station_id": "2", "name": "B", "lat": 1.0, "lon": 2.0, "capacity": 10, "collected_at_utc": 1}]
    b = list(reversed([{**r, "collected_at_utc": 999} for r in a]))
    assert stations_fingerprint(a) == stations_fingerprint(b)
    b[0]["capacity"] = 11
    assert stations_fingerprint(a) != stations_fingerprint(b)
