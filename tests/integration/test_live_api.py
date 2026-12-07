"""Test d'intégration contre la VRAIE API Vélib' (réseau requis).

Désactivé par défaut. Lancement : pytest -m live
"""

import pytest

from src.settings import Settings
from src.data.client import GbfsClient
from src.data.collector import Collector
from src.data.storage import LocalStore


@pytest.mark.live
def test_one_real_collection(tmp_path):
    settings = Settings(data_dir=tmp_path)
    with GbfsClient(settings.base_url) as client:
        results = Collector(settings, client, LocalStore(tmp_path)).run_once()
    outcomes = {r.feed: r for r in results}
    assert outcomes["station_status"].outcome == "stored"
    assert outcomes["station_status"].n_rows > 1000  # ordre de grandeur constaté : ~1 500 stations
    assert outcomes["station_information"].outcome == "stored"
