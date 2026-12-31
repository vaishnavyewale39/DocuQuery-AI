"""Hybrid retrieval combining FAISS semantic search and BM25 keyword search."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25."""
    return _TOKEN_PATTERN.findall(text.lower())


@dataclass
class RetrievalConfig:
    """Configurable parameters for hybrid retrieval."""

    top_k: int = 5
    semantic_weight: float = 0.65
    bm25_weight: float = 0.35
    min_relevance_score: float = 0.20
    candidate_multiplier: int = 3
    rrf_k: int = 60


@dataclass
class RetrievedChunk:
    """A retrieved chunk with provenance and relevance scores."""

    document: str
    page: int | str
    content: str
    chunk_id: str
    semantic_score: float
    bm25_score: float
    hybrid_score: float
    extraction_method: str = "text"


class HybridRetriever:
    """Combines FAISS semantic search with BM25 lexical search and relevance filtering."""

    def __init__(
        self,
        vector_store: Optional[FAISS],
        chunks: list[Document],
    ) -> None:
        self.vector_store = vector_store
        self.chunks = list(chunks)
        self._chunk_by_id: dict[str, Document] = {}
        self._tokenized_corpus: list[list[str]] = []
        self._bm25: Optional[BM25Okapi] = None
        self._build_bm25()

    def _build_bm25(self) -> None:
        self._chunk_by_id.clear()
        self._tokenized_corpus = []
        for idx, doc in enumerate(self.chunks):
            cid = doc.metadata.get("chunk_id") or f"chunk::{idx}"
            doc.metadata["chunk_id"] = cid
            self._chunk_by_id[cid] = doc
            self._tokenized_corpus.append(tokenize(doc.page_content))

        if self._tokenized_corpus:
            self._bm25 = BM25Okapi(self._tokenized_corpus)
        else:
            self._bm25 = None

    @staticmethod
    def _chunk_key(doc: Document, fallback_idx: int = 0) -> str:
        cid = doc.metadata.get("chunk_id")
        if cid:
            return str(cid)
        src = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        return f"{src}::p{page}::{hash(doc.page_content)}::{fallback_idx}"

    @staticmethod
    def _distance_to_similarity(score: float) -> float:
        """Convert FAISS L2 distance to a bounded [0, 1] similarity score."""
        # LangChain FAISS returns L2 distance (lower is better, 0 is identical).
        return 1.0 / (1.0 + max(0.0, float(score)))

    def retrieve(
        self,
        query: str,
        config: Optional[RetrievalConfig] = None,
    ) -> list[RetrievedChunk]:
        """Run hybrid retrieval, fuse rankings, deduplicate, and filter by relevance."""
        cfg = config or RetrievalConfig()
        clean_query = (query or "").strip()
        if not clean_query or not self.chunks:
            return []

        candidate_k = min(len(self.chunks), max(cfg.top_k * cfg.candidate_multiplier, 10))

        # 1. FAISS semantic search
        semantic_ranks: dict[str, int] = {}
        semantic_scores: dict[str, float] = {}
        docs_by_key: dict[str, Document] = {}

        if self.vector_store is not None:
            faiss_results = self.vector_store.similarity_search_with_score(
                clean_query,
                k=candidate_k,
            )
            for rank, (doc, raw_dist) in enumerate(faiss_results, start=1):
                key = self._chunk_key(doc, rank)
                docs_by_key[key] = doc
                sim = self._distance_to_similarity(raw_dist)
                if key not in semantic_ranks:
                    semantic_ranks[key] = rank
                    semantic_scores[key] = sim

        # 2. BM25 keyword search
        bm25_ranks: dict[str, int] = {}
        bm25_norm_scores: dict[str, float] = {}

        if self._bm25 is not None:
            query_tokens = tokenize(clean_query)
            if query_tokens:
                raw_bm25 = self._bm25.get_scores(query_tokens)
                max_bm25 = float(max(raw_bm25)) if len(raw_bm25) > 0 else 0.0
                if max_bm25 > 0.0:
                    scored_indices = sorted(
                        (
                            (idx, float(score))
                            for idx, score in enumerate(raw_bm25)
                            if score > 0.0
                        ),
                        key=lambda item: item[1],
                        reverse=True,
                    )[:candidate_k]

                    for rank, (idx, raw_score) in enumerate(scored_indices, start=1):
                        doc = self.chunks[idx]
                        key = self._chunk_key(doc, idx)
                        docs_by_key[key] = doc
                        bm25_ranks[key] = rank
                        bm25_norm_scores[key] = raw_score / max_bm25

        if not docs_by_key:
            return []

        # 3. Weighted Reciprocal Rank Fusion + normalized score blend
        total_weight = max(cfg.semantic_weight + cfg.bm25_weight, 1e-6)
        w_sem = cfg.semantic_weight / total_weight
        w_bm25 = cfg.bm25_weight / total_weight
        max_rrf = 1.0 / (cfg.rrf_k + 1)

        combined: list[RetrievedChunk] = []
        for key, doc in docs_by_key.items():
            sem_sim = semantic_scores.get(key, 0.0)
            bm25_sim = bm25_norm_scores.get(key, 0.0)

            rrf_sem = (1.0 / (cfg.rrf_k + semantic_ranks[key])) / max_rrf if key in semantic_ranks else 0.0
            rrf_bm25 = (1.0 / (cfg.rrf_k + bm25_ranks[key])) / max_rrf if key in bm25_ranks else 0.0

            rrf_blend = w_sem * rrf_sem + w_bm25 * rrf_bm25
            score_blend = w_sem * sem_sim + w_bm25 * bm25_sim
            hybrid_score = 0.5 * rrf_blend + 0.5 * score_blend

            # Relevance filtering: reject chunks that are weak on both semantic and lexical signals
            if max(sem_sim, bm25_sim) < cfg.min_relevance_score:
                continue

            combined.append(
                RetrievedChunk(
                    document=str(doc.metadata.get("source", "Unknown PDF")),
                    page=doc.metadata.get("page", "Unknown"),
                    content=doc.page_content,
                    chunk_id=key,
                    semantic_score=round(sem_sim, 4),
                    bm25_score=round(bm25_sim, 4),
                    hybrid_score=round(hybrid_score, 4),
                    extraction_method=str(doc.metadata.get("extraction_method", "text")),
                )
            )

        combined.sort(key=lambda item: item.hybrid_score, reverse=True)
        return combined[: cfg.top_k]
