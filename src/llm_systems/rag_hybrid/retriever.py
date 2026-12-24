"""Offline-first chunking, BM25/lexical scoring, and RRF hybrid retrieval."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    page: int = 1


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


def chunk_text(
    doc_id: str,
    text: str,
    *,
    chunk_size: int = 400,
    overlap: int = 60,
    page: int = 1,
) -> list[Chunk]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and < chunk_size.")

    cleaned = " ".join(text.split())
    if not cleaned:
        return []

    chunks: list[Chunk] = []
    step = chunk_size - overlap
    start = 0
    idx = 0
    while start < len(cleaned):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}#p{page}#c{idx}",
                    text=piece,
                    page=page,
                )
            )
            idx += 1
        start += step
    return chunks


def rrf_fuse(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion across multiple ranked chunk_id lists."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in ranked_lists:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


class HybridRetriever:
    """BM25 lexical retriever with optional precomputed dense scores fused via RRF."""

    def __init__(self, chunks: list[Chunk], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.by_id = {c.chunk_id: c for c in self.chunks}
        self.k1 = k1
        self.b = b

        self._tokens = [tokenize(c.text) for c in self.chunks]
        self._lengths = [len(t) for t in self._tokens]
        self._avg_len = (sum(self._lengths) / len(self._lengths)) if self._lengths else 1.0

        df: Counter[str] = Counter()
        self._tfs: list[Counter[str]] = []
        for toks in self._tokens:
            tf = Counter(toks)
            self._tfs.append(tf)
            for term in tf:
                df[term] += 1

        n_docs = len(self.chunks)
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search_bm25(self, query: str, *, top_k: int = 5) -> list[SearchHit]:
        q_terms = tokenize(query)
        if not q_terms or not self.chunks:
            return []

        scored: list[SearchHit] = []
        for chunk, tf, dl in zip(self.chunks, self._tfs, self._lengths, strict=True):
            score = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * (dl / max(self._avg_len, 1e-9)))
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                score += idf * (f * (self.k1 + 1.0)) / (f + norm)
            if score > 0.0:
                scored.append(SearchHit(chunk=chunk, score=score))

        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:top_k]

    def search_hybrid(
        self,
        query: str,
        *,
        dense_ranking: list[str] | None = None,
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[SearchHit]:
        bm25_ids = [h.chunk.chunk_id for h in self.search_bm25(query, top_k=max(top_k * 2, 10))]
        rankings = [bm25_ids]
        if dense_ranking:
            rankings.append(dense_ranking)
        fused = rrf_fuse(rankings, k=rrf_k)[:top_k]
        return [
            SearchHit(chunk=self.by_id[cid], score=score)
            for cid, score in fused
            if cid in self.by_id
        ]
