"""Tests for HybridRetriever (FAISS + BM25, deduplication, and relevance filtering)."""

from __future__ import annotations

from langchain_core.documents import Document

from modules.retrieval import HybridRetriever, RetrievalConfig


class _FakeVectorStore:
    """Minimal FAISS-like stub returning deterministic L2 distances."""

    def __init__(self, scored_docs: list[tuple[Document, float]]) -> None:
        self._scored_docs = scored_docs

    def similarity_search_with_score(self, query: str, k: int = 4):
        return self._scored_docs[:k]


def test_hybrid_retrieval_combines_faiss_and_bm25_and_deduplicates():
    doc1 = Document(
        page_content="FAISS dense vector search uses gemini-embedding-001 embeddings.",
        metadata={"source": "arch.pdf", "page": 1, "chunk_id": "c1"},
    )
    doc2 = Document(
        page_content="BM25 keyword search excels at exact identifiers like RRF-60.",
        metadata={"source": "arch.pdf", "page": 2, "chunk_id": "c2"},
    )
    doc3 = Document(
        page_content="Unrelated cooking recipe about baking chocolate cake.",
        metadata={"source": "other.pdf", "page": 1, "chunk_id": "c3"},
    )

    fake_vs = _FakeVectorStore([(doc1, 0.2), (doc2, 0.9), (doc3, 5.0)])
    retriever = HybridRetriever(fake_vs, [doc1, doc2, doc3])

    cfg = RetrievalConfig(top_k=3, min_relevance_score=0.20)
    results = retriever.retrieve("RRF-60 keyword search", config=cfg)

    chunk_ids = [r.chunk_id for r in results]
    assert len(chunk_ids) == len(set(chunk_ids))  # no duplicates
    assert "c2" in chunk_ids
    assert results[0].document == "arch.pdf"


def test_hybrid_retrieval_filters_irrelevant_results():
    doc = Document(
        page_content="Quarterly sales report for European retail stores.",
        metadata={"source": "sales.pdf", "page": 1, "chunk_id": "s1"},
    )
    # Very large L2 distance -> semantic similarity ~ 0.01, and no BM25 token overlap
    fake_vs = _FakeVectorStore([(doc, 99.0)])
    retriever = HybridRetriever(fake_vs, [doc])

    cfg = RetrievalConfig(top_k=3, min_relevance_score=0.25)
    results = retriever.retrieve("quantum chromodynamics quarks", config=cfg)
    assert results == []
