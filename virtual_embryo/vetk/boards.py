"""Board contracts from the challenge's public panel index: gene panel, cell-count limits, coordinates.

The index and gene files are downloaded once from virtualembryo.ai and cached (``$VETK_CACHE``, default
``~/.cache/vetk``). On a machine without internet, copy the cache directory over, or point ``$VETK_CACHE`` at a
directory holding ``index.json`` and the ``*.genes.txt`` files.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

BASE = "https://virtualembryo.ai/challenge/panels/"  # X: public panel index of the challenge site


def cache_dir() -> Path:
    d = Path(os.environ.get("VETK_CACHE", Path.home() / ".cache" / "vetk"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _fetch(name: str, refresh: bool = False) -> bytes:
    p = cache_dir() / name
    if refresh or not p.exists():
        req = urllib.request.Request(BASE + name, headers={"User-Agent": "vetk"})  # the default agent is refused
        with urllib.request.urlopen(req, timeout=60) as r:
            p.write_bytes(r.read())
    return p.read_bytes()


def index(refresh: bool = False) -> dict:
    """All boards, keyed like ``"T2:heart:test_extrap"``."""
    return json.loads(_fetch("index.json", refresh))


def board(key: str) -> dict:
    idx = index()
    if key not in idx:
        raise KeyError(f"unknown board {key!r}; known: {', '.join(idx)}")
    return idx[key]


def genes(key: str) -> list[str]:
    """The board's gene panel in the required column order, checked against the index's checksum."""
    b = board(key)
    g = [l.strip() for l in _fetch(b["genes_file"]).decode().splitlines() if l.strip()]
    # The index's genes_sha256 is the first 16 hex digits of sha256("\n".join(genes)).
    h = hashlib.sha256("\n".join(g).encode()).hexdigest()[:16]
    if h != b["genes_sha256"] or len(g) != b["n_genes"]:
        g = [l.strip() for l in _fetch(b["genes_file"], refresh=True).decode().splitlines() if l.strip()]
        h = hashlib.sha256("\n".join(g).encode()).hexdigest()[:16]
        if h != b["genes_sha256"]:
            raise ValueError(f"{key}: gene panel checksum {h} != index {b['genes_sha256']}")
    return g
