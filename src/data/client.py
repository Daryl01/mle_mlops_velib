"""Client HTTP du flux GBFS : timeout, nouvelles tentatives bornées avec backoff exponentiel + jitter,
prise en compte de HTTP 429 (Retry-After)."""

from __future__ import annotations

import logging
import random
import ssl
import time
from dataclasses import dataclass
from typing import Callable

import httpx

from src.logging_utils import log_event

RETRYABLE_STATUS = {429, 500, 502, 503, 504}

logger = logging.getLogger("velib.client")


class FetchError(RuntimeError):
    """Échec définitif après toutes les tentatives."""

    def __init__(self, message: str, *, status_code: int | None = None, attempts: int = 0) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.attempts = attempts


@dataclass
class FetchResult:
    url: str
    status_code: int
    content: bytes
    elapsed_s: float
    attempts: int


def system_ssl_context() -> ssl.SSLContext | bool:
    """Contexte TLS basé sur le magasin de certificats du système (Windows, macOS, Linux).

    Évite les échecs CERTIFICATE_VERIFY_FAILED derrière un proxy/antivirus qui inspecte HTTPS,
    sans jamais désactiver la vérification. Repli sur la vérification par défaut si truststore absent.
    """
    try:
        import truststore
    except ImportError:
        return True
    return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("Retry-After")
    if value is None:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None  # format date HTTP non géré : on retombe sur le backoff


class GbfsClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_s: float = 10.0,
        max_retries: int = 3,
        backoff_base_s: float = 1.0,
        backoff_max_s: float = 20.0,
        user_agent: str = "velib-mlops-student-project/0.1",
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        rng: random.Random | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.max_retries = max_retries
        self.backoff_base_s = backoff_base_s
        self.backoff_max_s = backoff_max_s
        self._sleep = sleep
        self._rng = rng or random.Random()
        self._client = httpx.Client(
            timeout=timeout_s,
            headers={"User-Agent": user_agent, "Accept": "application/json"},
            transport=transport,
            verify=system_ssl_context(),
            follow_redirects=True,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GbfsClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def url_for(self, feed: str) -> str:
        return f"{self.base_url}/{feed}.json"

    def backoff_delay(self, attempt: int) -> float:
        """Délai avant la tentative suivante : base * 2^(attempt-1) + jitter, plafonné."""
        delay = self.backoff_base_s * (2 ** (attempt - 1))
        delay += self._rng.uniform(0, self.backoff_base_s)
        return min(delay, self.backoff_max_s)

    def fetch(self, feed: str) -> FetchResult:
        url = self.url_for(feed)
        total_attempts = self.max_retries + 1
        last_status: int | None = None
        last_error = "inconnue"
        for attempt in range(1, total_attempts + 1):
            start = time.monotonic()
            try:
                response = self._client.get(url)
            except httpx.TimeoutException as exc:
                last_error, last_status, wait = f"timeout: {exc}", None, None
            except httpx.TransportError as exc:
                last_error, last_status, wait = f"erreur réseau: {exc}", None, None
            else:
                elapsed = time.monotonic() - start
                if response.status_code == 200:
                    return FetchResult(url, 200, response.content, elapsed, attempt)
                last_status = response.status_code
                last_error = f"HTTP {response.status_code}"
                if response.status_code not in RETRYABLE_STATUS:
                    raise FetchError(last_error, status_code=last_status, attempts=attempt)
                wait = _retry_after_seconds(response) if response.status_code == 429 else None

            if attempt == total_attempts:
                break
            delay = min(wait, self.backoff_max_s) if wait is not None else self.backoff_delay(attempt)
            log_event(
                logger,
                logging.WARNING,
                "fetch_retry",
                feed=feed,
                attempt=attempt,
                error=last_error,
                retry_in_s=round(delay, 2),
            )
            self._sleep(delay)

        raise FetchError(
            f"échec après {total_attempts} tentatives : {last_error}",
            status_code=last_status,
            attempts=total_attempts,
        )
