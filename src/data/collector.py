"""Collecteur Vélib' : un relevé par intervalle, idempotent, tolérant aux pannes.

Usage :
    python -m src.data.make_dataset --once            # un seul relevé
    python -m src.data.make_dataset                   # boucle continue (Ctrl+C pour arrêter)
    python -m src.data.make_dataset --duration-s 600  # boucle pendant 10 minutes
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from src.settings import Settings, load_dotenv
from src.data.client import FetchError, GbfsClient
from src.data.schemas import (
    SnapshotError,
    normalize_station_information,
    normalize_station_status,
)
from src.data.storage import LocalStore, stations_fingerprint
from src.logging_utils import log_event, setup_logging

logger = logging.getLogger("velib.collector")


def utc_now() -> datetime:
    now = datetime.now(timezone.utc)
    return now.replace(microsecond=(now.microsecond // 1000) * 1000)  # précision ms (schéma Parquet)


@dataclass
class TickResult:
    feed: str
    outcome: str  # stored | already_stored | fetch_error | invalid_json | invalid_snapshot | unchanged
    source_ts: int | None = None
    n_rows: int = 0
    n_rejected: int = 0


class Collector:
    def __init__(
        self,
        settings: Settings,
        client: GbfsClient,
        store: LocalStore,
        *,
        now: Callable[[], datetime] = utc_now,
    ) -> None:
        self.settings = settings
        self.client = client
        self.store = store
        self.now = now
        self.state = store.load_state()
        self.state.setdefault("counters", {})
        self._stop = threading.Event()

    # ------------------------------------------------------------------ état
    def _count(self, key: str, n: int = 1) -> None:
        self.state["counters"][key] = self.state["counters"].get(key, 0) + n

    def _persist_state(self) -> None:
        self.state["updated_at_utc"] = self.now().isoformat()
        self.store.save_state(self.state)

    # ------------------------------------------------------------- un relevé
    def collect_feed(self, feed: str) -> TickResult:
        collected_at = self.now()
        try:
            res = self.client.fetch(feed)
        except FetchError as exc:
            self._count(f"{feed}.fetch_error")
            self.state["consecutive_failures"] = self.state.get("consecutive_failures", 0) + 1
            self.store.append_errors(
                [{"collected_at_utc": collected_at, "feed": feed, "type": "fetch_error",
                  "status_code": exc.status_code, "attempts": exc.attempts, "message": str(exc)}],
                collected_at,
            )
            log_event(logger, logging.ERROR, "fetch_failed", feed=feed, status_code=exc.status_code,
                      attempts=exc.attempts, error=str(exc))
            return TickResult(feed, "fetch_error")

        try:
            payload = json.loads(res.content)
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            self._count(f"{feed}.invalid_json")
            self.state["consecutive_failures"] = self.state.get("consecutive_failures", 0) + 1
            body_path = self.store.save_invalid_body(res.content, collected_at)
            self.store.append_errors(
                [{"collected_at_utc": collected_at, "feed": feed, "type": "invalid_json",
                  "message": str(exc), "body_path": str(body_path)}],
                collected_at,
            )
            log_event(logger, logging.ERROR, "invalid_json", feed=feed, body_path=str(body_path))
            return TickResult(feed, "invalid_json")

        normalize = normalize_station_status if feed == "station_status" else normalize_station_information
        try:
            snap = normalize(payload, collected_at)
        except SnapshotError as exc:
            self._count(f"{feed}.invalid_snapshot")
            self.state["consecutive_failures"] = self.state.get("consecutive_failures", 0) + 1
            body_path = self.store.save_invalid_body(res.content, collected_at)
            self.store.append_errors(
                [{"collected_at_utc": collected_at, "feed": feed, "type": "invalid_snapshot",
                  "message": str(exc), "body_path": str(body_path)}],
                collected_at,
            )
            log_event(logger, logging.ERROR, "invalid_snapshot", feed=feed, error=str(exc))
            return TickResult(feed, "invalid_snapshot")

        # La requête a abouti avec un contenu exploitable.
        self.state["consecutive_failures"] = 0
        self.state[f"{feed}.last_success_collected_at_utc"] = collected_at.isoformat()
        lag_s = (collected_at - snap.source_last_updated_utc).total_seconds()

        if self.store.has_snapshot(feed, snap.source_ts):
            self._count(f"{feed}.already_stored")
            log_event(logger, logging.DEBUG, "snapshot_already_stored", feed=feed, source_ts=snap.source_ts)
            return TickResult(feed, "already_stored", snap.source_ts)

        fp = None
        if feed == "station_information":
            fp = stations_fingerprint(snap.rows)
            if fp == self.state.get("station_information.fingerprint"):
                self._count(f"{feed}.unchanged")
                log_event(logger, logging.INFO, "station_information_unchanged", source_ts=snap.source_ts)
                return TickResult(feed, "unchanged", snap.source_ts, len(snap.rows))

        last_ts = self.state.get(f"{feed}.last_source_ts")
        if last_ts is not None and snap.source_ts < last_ts:
            self._count(f"{feed}.out_of_order")
            log_event(logger, logging.WARNING, "snapshot_out_of_order", feed=feed,
                      source_ts=snap.source_ts, last_source_ts=last_ts)

        if self.settings.keep_raw:
            self.store.write_raw(feed, snap.source_ts, res.content)
        path = self.store.write_interim(feed, snap.source_ts, snap.rows)
        if snap.rejects:
            self._count(f"{feed}.rejected_rows", len(snap.rejects))
            self.store.append_errors(
                [{"collected_at_utc": collected_at, "feed": feed, "type": "rejected_row",
                  "source_ts": snap.source_ts, **r} for r in snap.rejects],
                collected_at,
            )
        self._count(f"{feed}.stored")
        if fp is not None:
            self.state["station_information.fingerprint"] = fp  # seulement après écriture réussie
        self.state[f"{feed}.last_source_ts"] = max(snap.source_ts, last_ts or 0)
        log_event(
            logger, logging.INFO, "snapshot_stored", feed=feed, source_ts=snap.source_ts,
            source_last_updated_utc=snap.source_last_updated_utc.isoformat(),
            n_input=snap.n_input, n_rows=len(snap.rows), n_rejected=len(snap.rejects),
            lag_s=round(lag_s, 1), fetch_s=round(res.elapsed_s, 3), attempts=res.attempts, path=str(path),
        )
        return TickResult(feed, "stored", snap.source_ts, len(snap.rows), len(snap.rejects))

    def run_once(self, *, include_station_information: bool = True) -> list[TickResult]:
        results = []
        if include_station_information:
            results.append(self._safe_collect("station_information"))
        results.append(self._safe_collect("station_status"))
        self._persist_state()
        return results

    def _safe_collect(self, feed: str) -> TickResult:
        """Dernier filet de sécurité : une erreur inattendue est journalisée, la boucle continue."""
        try:
            return self.collect_feed(feed)
        except Exception as exc:  # noqa: BLE001
            self._count(f"{feed}.unexpected_error")
            log_event(logger, logging.ERROR, "unexpected_error", feed=feed, error=repr(exc))
            logger.debug("trace", exc_info=True)
            return TickResult(feed, "unexpected_error")

    # ---------------------------------------------------------------- boucle
    def stop(self, *_args) -> None:
        log_event(logger, logging.INFO, "stop_requested")
        self._stop.set()

    def run_forever(self, duration_s: float | None = None) -> None:
        interval = self.settings.poll_interval_s
        info_every = self.settings.station_info_interval_s
        start = time.monotonic()
        next_tick = start
        last_info = None
        log_event(logger, logging.INFO, "collector_started", interval_s=interval,
                  station_info_interval_s=info_every, data_dir=str(self.store.root),
                  keep_raw=self.settings.keep_raw)
        while not self._stop.is_set():
            if duration_s is not None and time.monotonic() - start >= duration_s:
                break
            tick_start = time.monotonic()
            include_info = last_info is None or tick_start - last_info >= info_every
            if include_info:
                last_info = tick_start
            self.run_once(include_station_information=include_info)

            next_tick += interval
            now = time.monotonic()
            if now > next_tick:  # relevé trop long : on saute les créneaux dépassés, sans rattrapage
                skipped = int((now - next_tick) // interval) + 1
                self._count("ticks_skipped", skipped)
                log_event(logger, logging.WARNING, "ticks_skipped", skipped=skipped)
                next_tick += skipped * interval
            self._stop.wait(max(0.0, next_tick - time.monotonic()))
        self._persist_state()
        log_event(logger, logging.INFO, "collector_stopped", counters=self.state.get("counters"))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Collecteur du flux GBFS Vélib' Métropole")
    p.add_argument("--once", action="store_true", help="un seul relevé puis arrêt")
    p.add_argument("--duration-s", type=float, default=None, help="durée maximale de la boucle")
    p.add_argument("--data-dir", type=Path, default=None, help="dossier de données (défaut : VELIB_DATA_DIR ou data)")
    p.add_argument("--interval-s", type=float, default=None, help="intervalle entre relevés (défaut : 30)")
    return p


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = build_arg_parser().parse_args(argv)
    settings = Settings.from_env()
    overrides = {}
    if args.data_dir is not None:
        overrides["data_dir"] = args.data_dir
    if args.interval_s is not None:
        overrides["poll_interval_s"] = args.interval_s
    if overrides:
        settings = Settings(**{**settings.__dict__, **overrides})

    store = LocalStore(settings.data_dir)
    setup_logging(settings.log_level, store.log_dir)
    with GbfsClient(
        settings.base_url,
        timeout_s=settings.http_timeout_s,
        max_retries=settings.max_retries,
        backoff_base_s=settings.backoff_base_s,
        backoff_max_s=settings.backoff_max_s,
        user_agent=settings.user_agent,
    ) as client:
        collector = Collector(settings, client, store)
        signal.signal(signal.SIGINT, collector.stop)
        if hasattr(signal, "SIGTERM"):
            signal.signal(signal.SIGTERM, collector.stop)
        if args.once:
            results = collector.run_once()
            return 0 if all(r.outcome in {"stored", "already_stored", "unchanged"} for r in results) else 1
        collector.run_forever(duration_s=args.duration_s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
