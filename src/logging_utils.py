"""Logs structurés JSON (une ligne par événement), vers la console et un fichier journalier."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts_utc": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(
                timespec="milliseconds"
            ),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


class DailyFileHandler(logging.Handler):
    """Écrit dans <log_dir>/collector-YYYY-MM-DD.jsonl (date UTC)."""

    def __init__(self, log_dir: Path, prefix: str = "collector") -> None:
        super().__init__()
        self.log_dir = Path(log_dir)
        self.prefix = prefix

    def emit(self, record: logging.LogRecord) -> None:
        try:
            day = datetime.fromtimestamp(record.created, tz=timezone.utc).strftime("%Y-%m-%d")
            self.log_dir.mkdir(parents=True, exist_ok=True)
            with open(self.log_dir / f"{self.prefix}-{day}.jsonl", "a", encoding="utf-8") as fh:
                fh.write(self.format(record) + "\n")
        except Exception:  # pragma: no cover - un log ne doit jamais faire tomber le collecteur
            self.handleError(record)


def setup_logging(level: str = "INFO", log_dir: Path | None = None) -> logging.Logger:
    logger = logging.getLogger("velib")
    logger.setLevel(level)
    logger.handlers.clear()
    logger.propagate = False
    formatter = JsonFormatter()
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)
    if log_dir is not None:
        file_handler = DailyFileHandler(log_dir)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def log_event(logger: logging.Logger, level: int, event: str, **fields) -> None:
    logger.log(level, event, extra={"fields": fields})
