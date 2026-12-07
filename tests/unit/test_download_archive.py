"""Tests du téléchargement de l'archive, sans réseau (client HTTP simulé, contenu SYNTHÉTIQUE)."""

from __future__ import annotations

import httpx
import pytest

from src.data import download_archive as da


def fake_client(content: bytes):
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=content))
    real = httpx.Client
    return lambda **kw: real(transport=transport, **{k: v for k, v in kw.items() if k != "verify"})


def test_download_writes_file_when_hash_matches(tmp_path, monkeypatch):
    content = b"archive synthetique"
    monkeypatch.setattr(da.httpx, "Client", fake_client(content))
    dest = tmp_path / "x" / "Sep.parquet"
    da.download(url="https://example.test/a", dest=dest, expected=da.sha256(content))
    assert dest.read_bytes() == content
    # deuxième appel : fichier déjà conforme, aucun téléchargement
    monkeypatch.setattr(da.httpx, "Client", None)
    da.download(url="https://example.test/a", dest=dest, expected=da.sha256(content))


def test_download_refuses_unexpected_content(tmp_path, monkeypatch):
    monkeypatch.setattr(da.httpx, "Client", fake_client(b"autre contenu"))
    dest = tmp_path / "Sep.parquet"
    with pytest.raises(RuntimeError):
        da.download(url="https://example.test/a", dest=dest, expected="0" * 64)
    assert not dest.exists()
