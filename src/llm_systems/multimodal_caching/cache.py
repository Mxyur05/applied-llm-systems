"""Multimodal message block builders and TTL-aware response caching."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def image_block_from_path(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    media_type, _ = mimetypes.guess_type(p.name)
    if not media_type or not media_type.startswith("image/"):
        media_type = "image/png"
    data_b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return {
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": media_type,
            "data": data_b64,
        },
    }


def pdf_document_block(path: str | Path, *, cache_control: bool = False) -> dict[str, Any]:
    p = Path(path)
    data_b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    block: dict[str, Any] = {
        "type": "document",
        "source": {
            "type": "base64",
            "media_type": "application/pdf",
            "data": data_b64,
        },
    }
    if cache_control:
        block["cache_control"] = {"type": "ephemeral"}
    return block


@dataclass
class CacheEntry:
    value: str
    expires_at: float


class ResponseCache:
    """Bounded LRU cache with TTL for deterministic LLM/tool outputs."""

    def __init__(self, *, max_entries: int = 256, default_ttl_s: float = 300.0) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive.")
        self.max_entries = max_entries
        self.default_ttl_s = default_ttl_s
        self._store: OrderedDict[str, CacheEntry] = OrderedDict()
        self.hits = 0
        self.misses = 0

    @staticmethod
    def make_key(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, key: str, *, now: float | None = None) -> str | None:
        ts = time.monotonic() if now is None else now
        entry = self._store.get(key)
        if entry is None:
            self.misses += 1
            return None
        if entry.expires_at <= ts:
            del self._store[key]
            self.misses += 1
            return None
        self._store.move_to_end(key)
        self.hits += 1
        return entry.value

    def set(self, key: str, value: str, *, ttl_s: float | None = None, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        ttl = self.default_ttl_s if ttl_s is None else ttl_s
        self._store[key] = CacheEntry(value=value, expires_at=ts + ttl)
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)
