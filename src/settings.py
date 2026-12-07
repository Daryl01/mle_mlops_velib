"""Configuration du projet, lue depuis les variables d'environnement (et un fichier .env optionnel)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BASE_URL = "https://velib-metropole-opendata.smovengo.cloud/opendata/Velib_Metropole"


def load_dotenv(path: str | Path = ".env") -> None:
    """Charge un fichier .env simple (CLE=valeur) sans écraser les variables déjà définies."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on", "oui"}


@dataclass(frozen=True)
class Settings:
    base_url: str = DEFAULT_BASE_URL
    data_dir: Path = Path("data")
    poll_interval_s: float = 30.0
    station_info_interval_s: float = 3600.0
    http_timeout_s: float = 10.0
    max_retries: int = 3
    backoff_base_s: float = 1.0
    backoff_max_s: float = 20.0
    keep_raw: bool = True
    log_level: str = "INFO"
    user_agent: str = "velib-mlops-student-project/0.1"

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ
        return cls(
            base_url=env.get("VELIB_BASE_URL", DEFAULT_BASE_URL).rstrip("/"),
            data_dir=Path(env.get("VELIB_DATA_DIR", "data")),
            poll_interval_s=float(env.get("VELIB_POLL_INTERVAL_S", 30)),
            station_info_interval_s=float(env.get("VELIB_STATION_INFO_INTERVAL_S", 3600)),
            http_timeout_s=float(env.get("VELIB_HTTP_TIMEOUT_S", 10)),
            max_retries=int(env.get("VELIB_MAX_RETRIES", 3)),
            keep_raw=_bool(env.get("VELIB_KEEP_RAW", "true")),
            log_level=env.get("VELIB_LOG_LEVEL", "INFO").upper(),
        )
