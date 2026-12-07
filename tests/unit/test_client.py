import random

import httpx
import pytest

from tests.conftest import BASE_URL, Responder, make_status_payload
from src.data.client import FetchError, GbfsClient


def make_client(responder, sleeps, **kw):
    return GbfsClient(
        BASE_URL,
        transport=httpx.MockTransport(responder),
        sleep=sleeps.append,
        rng=random.Random(0),
        **kw,
    )


def test_success_first_try():
    sleeps = []
    client = make_client(Responder({"station_status": [make_status_payload()]}), sleeps)
    res = client.fetch("station_status")
    assert res.status_code == 200 and res.attempts == 1 and sleeps == []


def test_timeout_then_success_retries_with_backoff():
    sleeps = []
    responder = Responder(
        {"station_status": [httpx.ReadTimeout("lent"), httpx.ConnectError("coupé"), make_status_payload()]}
    )
    res = make_client(responder, sleeps).fetch("station_status")
    assert res.attempts == 3
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 2.0 and 2.0 <= sleeps[1] <= 3.0  # base*2^(n-1) + jitter[0, base]


def test_5xx_exhausts_retries_then_raises():
    sleeps = []
    responder = Responder({"station_status": [httpx.Response(503)]})
    with pytest.raises(FetchError) as exc:
        make_client(responder, sleeps, max_retries=3).fetch("station_status")
    assert exc.value.attempts == 4 and exc.value.status_code == 503
    assert len(responder.calls) == 4 and len(sleeps) == 3


def test_404_is_not_retried():
    sleeps = []
    responder = Responder({"station_status": [httpx.Response(404)]})
    with pytest.raises(FetchError) as exc:
        make_client(responder, sleeps).fetch("station_status")
    assert exc.value.attempts == 1 and len(responder.calls) == 1 and sleeps == []


def test_429_honours_retry_after_capped():
    sleeps = []
    responder = Responder(
        {"station_status": [httpx.Response(429, headers={"Retry-After": "7"}),
                            httpx.Response(429, headers={"Retry-After": "999"}),
                            make_status_payload()]}
    )
    res = make_client(responder, sleeps, backoff_max_s=20).fetch("station_status")
    assert res.attempts == 3 and sleeps == [7.0, 20.0]


def test_backoff_is_capped():
    client = GbfsClient(BASE_URL, backoff_base_s=1, backoff_max_s=5, rng=random.Random(0))
    assert client.backoff_delay(10) == 5
    client.close()
