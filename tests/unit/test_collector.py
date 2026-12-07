import json
import random

import httpx
import pyarrow.parquet as pq

from tests.conftest import (
    BASE_URL,
    Responder,
    make_info_payload,
    make_station,
    make_status_payload,
)
from src.settings import Settings
from src.data.client import GbfsClient
from src.data.collector import Collector
from src.data.storage import LocalStore


def build(tmp_path, script, clock, **settings_kw):
    responder = Responder(script)
    client = GbfsClient(BASE_URL, transport=httpx.MockTransport(responder), sleep=lambda s: None,
                        rng=random.Random(0), max_retries=2)
    settings = Settings(data_dir=tmp_path, **settings_kw)
    return Collector(settings, client, LocalStore(tmp_path), now=clock), responder


def parquet_files(tmp_path, feed="station_status"):
    return sorted((tmp_path / "interim" / feed).rglob("*.parquet"))


def errors(tmp_path):
    lines = []
    for f in (tmp_path / "errors").rglob("errors.jsonl"):
        lines += [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines()]
    return lines


def test_store_then_same_snapshot_is_idempotent(tmp_path, clock):
    c, _ = build(tmp_path, {"station_status": [make_status_payload(ts=100)]}, clock)
    assert c.collect_feed("station_status").outcome == "stored"
    assert c.collect_feed("station_status").outcome == "already_stored"
    assert len(parquet_files(tmp_path)) == 1
    assert len(list((tmp_path / "raw").rglob("*.json.gz"))) == 1


def test_restart_does_not_duplicate(tmp_path, clock):
    c1, _ = build(tmp_path, {"station_status": [make_status_payload(ts=100)]}, clock)
    c1.run_once(include_station_information=False)
    c2, _ = build(tmp_path, {"station_status": [make_status_payload(ts=100), make_status_payload(ts=160)]}, clock)
    assert c2.collect_feed("station_status").outcome == "already_stored"
    assert c2.collect_feed("station_status").outcome == "stored"
    assert len(parquet_files(tmp_path)) == 2
    assert c2.state["counters"]["station_status.stored"] == 2  # compteur repris depuis l'état persisté


def test_invalid_json_is_logged_and_body_kept(tmp_path, clock):
    c, _ = build(tmp_path, {"station_status": [b"<html>maintenance</html>"]}, clock)
    assert c.collect_feed("station_status").outcome == "invalid_json"
    assert parquet_files(tmp_path) == []
    errs = errors(tmp_path)
    assert errs[0]["type"] == "invalid_json"
    assert list((tmp_path / "errors").rglob("invalid_*.bin"))[0].read_bytes() == b"<html>maintenance</html>"
    assert c.state["consecutive_failures"] == 1


def test_fetch_failure_then_recovery_resets_failures(tmp_path, clock):
    c, _ = build(
        tmp_path,
        {"station_status": [httpx.Response(503), httpx.Response(503), httpx.Response(503),
                            make_status_payload(ts=100)]},
        clock,
    )
    assert c.collect_feed("station_status").outcome == "fetch_error"
    assert c.state["consecutive_failures"] == 1
    assert errors(tmp_path)[0]["status_code"] == 503
    assert c.collect_feed("station_status").outcome == "stored"
    assert c.state["consecutive_failures"] == 0


def test_rejected_rows_go_to_error_log_not_silently_dropped(tmp_path, clock):
    payload = make_status_payload(ts=100, stations=[make_station(1), make_station(2, num_docks_available=-3)])
    c, _ = build(tmp_path, {"station_status": [payload]}, clock)
    res = c.collect_feed("station_status")
    assert (res.outcome, res.n_rows, res.n_rejected) == ("stored", 1, 1)
    errs = errors(tmp_path)
    assert errs[0]["type"] == "rejected_row" and errs[0]["raw"]["station_id"] == 2


def test_station_information_only_stored_when_changed(tmp_path, clock):
    c, _ = build(
        tmp_path,
        {"station_information": [make_info_payload(ts=100), make_info_payload(ts=200),
                                 make_info_payload(ts=300, capacity=25)]},
        clock,
    )
    assert c.collect_feed("station_information").outcome == "stored"
    assert c.collect_feed("station_information").outcome == "unchanged"
    assert c.collect_feed("station_information").outcome == "stored"
    assert len(parquet_files(tmp_path, "station_information")) == 2


def test_out_of_order_snapshot_is_kept_and_counted(tmp_path, clock):
    c, _ = build(tmp_path, {"station_status": [make_status_payload(ts=200), make_status_payload(ts=100)]}, clock)
    c.collect_feed("station_status")
    assert c.collect_feed("station_status").outcome == "stored"
    assert c.state["counters"]["station_status.out_of_order"] == 1
    assert c.state["station_status.last_source_ts"] == 200


def test_written_rows_match_payload(tmp_path, clock):
    c, _ = build(tmp_path, {"station_status": [make_status_payload(ts=100)]}, clock)
    c.collect_feed("station_status")
    table = pq.read_table(parquet_files(tmp_path)[0]).to_pylist()
    assert [r["station_id"] for r in table] == ["1", "2"]
    assert table[0]["collected_at_utc"] == clock.current


def test_run_forever_stops_after_duration(tmp_path, clock):
    c, responder = build(
        tmp_path,
        {"station_status": [make_status_payload(ts=100)], "station_information": [make_info_payload()]},
        clock,
        poll_interval_s=0.05,
    )
    c.run_forever(duration_s=0.3)
    assert responder.calls.count("station_information") == 1  # référentiel au démarrage seulement
    assert responder.calls.count("station_status") >= 2
    assert c.store.state_path.exists()
