"""Offline tests for Module 4 (rag_hybrid) chunking, BM25, and RRF fusion."""

from __future__ import annotations

from llm_systems.rag_hybrid import HybridRetriever, chunk_text, rrf_fuse


def test_chunk_text_and_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(200))
    chunks = chunk_text("doc1", text, chunk_size=120, overlap=20, page=2)
    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "doc1#p2#c0"
    assert chunks[0].page == 2


def test_bm25_and_hybrid_rrf() -> None:
    c1 = chunk_text("a", "BM25 lexical search finds exact error codes like E_TIMEOUT.", page=1)
    c2 = chunk_text("b", "Dense embeddings capture semantic paraphrases and synonyms.", page=1)
    retriever = HybridRetriever(c1 + c2)

    bm25_hits = retriever.search_bm25("E_TIMEOUT", top_k=2)
    assert bm25_hits[0].chunk.doc_id == "a"

    # Dense ranking favors doc b, RRF should still surface both with balanced weights
    fused_ids = [cid for cid, _ in rrf_fuse([[c1[0].chunk_id, c2[0].chunk_id], [c2[0].chunk_id]])]
    assert set(fused_ids) == {c1[0].chunk_id, c2[0].chunk_id}

    hybrid_hits = retriever.search_hybrid(
        "E_TIMEOUT", dense_ranking=[c2[0].chunk_id], top_k=2
    )
    assert len(hybrid_hits) == 2
