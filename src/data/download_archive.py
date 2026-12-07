"""Téléchargement de l'archive DisPatch70 (Hugging Face), étape 1 du pipeline DVC.

Usage, depuis la racine du dépôt : python -m src.data.download_archive

Le fichier est vérifié par son empreinte SHA-256 : si le contenu publié change, le script s'arrête au lieu de
fournir silencieusement d'autres données au modèle. Archive sans licence déclarée : usage interne (décision D15).
"""

from __future__ import annotations

import argparse
import hashlib
import ssl
import sys
from pathlib import Path

import httpx

URL = ("https://huggingface.co/datasets/hulnegy/DisPatch70/resolve/main/"
       "station_status/paris/smovengo/2025/Sep.parquet")
DEST = Path("data/external/dispatch70/paris/2025/Sep.parquet")
EXPECTED_SHA256 = "39112dfa03efe98acd1e624e3669d30060991f14e39c89583f90c5fdc49ff169"  # fichier du 03/12/2026


def _verify():
    try:  # magasin de certificats du système (utile derrière un proxy ou un antivirus)
        import truststore
        return truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    except ImportError:
        return True


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def download(url: str = URL, dest: Path = DEST, expected: str = EXPECTED_SHA256, timeout: float = 120) -> Path:
    if dest.exists() and sha256(dest.read_bytes()) == expected:
        print(f"déjà présent et conforme : {dest}")
        return dest
    with httpx.Client(verify=_verify(), follow_redirects=True, timeout=timeout) as client:
        r = client.get(url)
        r.raise_for_status()
    got = sha256(r.content)
    if got != expected:
        raise RuntimeError(f"empreinte inattendue pour {url} : {got} (attendue {expected})")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.replace(dest)  # écriture atomique
    print(f"téléchargé : {dest} ({len(r.content) / 1e6:.1f} Mo), empreinte conforme")
    return dest


def main() -> int:
    parser = argparse.ArgumentParser(description="Télécharge l'archive DisPatch70 de septembre 2025.")
    parser.add_argument("--dest", default=str(DEST))
    args = parser.parse_args()
    download(dest=Path(args.dest))
    return 0


if __name__ == "__main__":
    sys.exit(main())
