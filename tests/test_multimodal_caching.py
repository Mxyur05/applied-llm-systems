"""Offline tests for Module 5 (multimodal_caching) blocks and TTL LRU cache."""

from __future__ import annotations

from pathlib import Path

from llm_systems.multimodal_caching import (
    ResponseCache,
    image_block_from_path,
    pdf_document_block,
)


def test_multimodal_blocks(tmp_path: Path) -> None:
    img = tmp_path / "sample.png"
    img.write_bytes(bytes.fromhex("89504e470d0a1a0a") + b"fake")
    ib = image_block_from_path(img)
    assert ib["type"] == "image"
    assert ib["source"]["media_type"] == "image/png"

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    pb = pdf_document_block(pdf, cache_control=True)
    assert pb["type"] == "document"
    assert pb["cache_control"] == {"type": "ephemeral"}


def test_response_cache_ttl_and_lru() -> None:
    cache = ResponseCache(max_entries=2, default_ttl_s=10.0)
    k1 = ResponseCache.make_key({"model": "m", "q": "a"})
    k2 = ResponseCache.make_key({"q": "a", "model": "m"})
    assert k1 == k2

    cache.set(k1, "v1", now=100.0)
    assert cache.get(k1, now=105.0) == "v1"
    assert cache.get(k1, now=110.0) is None

    k3 = ResponseCache.make_key({"model": "m", "q": "b"})
    k4 = ResponseCache.make_key({"model": "m", "q": "c"})
    cache.set(k3, "v3", now=200.0)
    cache.set(k4, "v4", now=201.0)
    cache.set(k1, "v1_new", now=202.0)
    assert cache.get(k3, now=203.0) is None
    assert cache.get(k4, now=203.0) == "v4"
    assert cache.get(k1, now=203.0) == "v1_new"
