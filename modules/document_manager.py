"""Multi-document workspace management synchronized with FAISS and BM25."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from modules.document_processor import (
    DocumentProcessingError,
    ExtractionResult,
    extract_pdf_bytes,
    split_documents,
)
from modules.gemini_client import get_embeddings
from modules.retrieval import HybridRetriever


@dataclass
class DocumentRecord:
    """Metadata and chunks for a single indexed PDF in the workspace."""

    doc_id: str
    filename: str
    file_hash: str
    page_count: int
    extracted_pages: int
    ocr_pages: list[int] = field(default_factory=list)
    chunk_count: int = 0
    status: str = "Indexed"
    status_detail: str = ""
    warnings: list[str] = field(default_factory=list)
    chunks: list[Document] = field(default_factory=list)
    raw_bytes: bytes = b""


class DocumentManager:
    """Maintains indexed PDFs, incremental FAISS vector store, and HybridRetriever."""

    def __init__(
        self,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.records: dict[str, DocumentRecord] = {}
        self.vector_store: Optional[FAISS] = None
        self._retriever: Optional[HybridRetriever] = None

    @property
    def all_chunks(self) -> list[Document]:
        chunks: list[Document] = []
        for record in self.records.values():
            chunks.extend(record.chunks)
        return chunks

    @property
    def total_documents(self) -> int:
        return len(self.records)

    @property
    def total_pages(self) -> int:
        return sum(rec.page_count for rec in self.records.values())

    @property
    def total_chunks(self) -> int:
        return sum(rec.chunk_count for rec in self.records.values())

    def get_retriever(self) -> Optional[HybridRetriever]:
        if not self.records or self.vector_store is None:
            return None
        if self._retriever is None:
            self._retriever = HybridRetriever(self.vector_store, self.all_chunks)
        return self._retriever

    def _resolve_unique_filename(self, filename: str) -> str:
        """Prevent accidental replacement when different files share a filename."""
        existing_names = {rec.filename for rec in self.records.values()}
        if filename not in existing_names:
            return filename

        stem, dot, ext = filename.rpartition(".")
        if not dot:
            stem, ext = filename, ""
        counter = 2
        while True:
            candidate = f"{stem} ({counter}).{ext}" if ext else f"{stem} ({counter})"
            if candidate not in existing_names:
                return candidate
            counter += 1

    def has_hash(self, file_hash: str) -> Optional[DocumentRecord]:
        for rec in self.records.values():
            if rec.file_hash == file_hash:
                return rec
        return None

    def add_pdf_bytes(
        self,
        raw_bytes: bytes,
        filename: str,
        *,
        enable_ocr: bool = True,
        api_key: Optional[str] = None,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> tuple[DocumentRecord, str]:
        """Extract, chunk, and incrementally index a PDF without dropping other docs.

        Returns (DocumentRecord, action_taken) where action_taken is 'added' or 'skipped_duplicate'.
        """
        extraction: ExtractionResult = extract_pdf_bytes(
            raw_bytes,
            filename,
            enable_ocr=enable_ocr,
            progress_callback=progress_callback,
        )

        # Skip re-embedding identical file content
        existing = self.has_hash(extraction.file_hash)
        if existing is not None:
            return existing, "skipped_duplicate"

        resolved_name = self._resolve_unique_filename(filename)
        for doc in extraction.documents:
            doc.metadata["source"] = resolved_name

        if not extraction.documents:
            raise DocumentProcessingError(
                f"No readable text found in '{filename}'. "
                + (" ".join(extraction.warnings) if extraction.warnings else "The PDF may contain only blank or unreadable images.")
            )

        doc_id = extraction.file_hash[:12]
        chunks = split_documents(
            extraction.documents,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            doc_id=doc_id,
        )

        embeddings = get_embeddings(api_key=api_key)
        chunk_ids = [c.metadata["chunk_id"] for c in chunks]

        if self.vector_store is None:
            self.vector_store = FAISS.from_documents(
                documents=chunks,
                embedding=embeddings,
                ids=chunk_ids,
            )
        else:
            self.vector_store.add_documents(chunks, ids=chunk_ids)

        if extraction.ocr_pages and extraction.ocr_failed_pages:
            status = "Partial OCR"
            detail = f"OCR on {len(extraction.ocr_pages)} page(s); {len(extraction.ocr_failed_pages)} failed."
        elif extraction.ocr_pages:
            status = "Indexed (OCR)"
            detail = f"OCR applied on {len(extraction.ocr_pages)} scanned page(s)."
        elif extraction.ocr_failed_pages:
            status = "Partial (No OCR)"
            detail = f"{len(extraction.ocr_failed_pages)} scanned page(s) skipped (Tesseract unavailable)."
        else:
            status = "Indexed"
            detail = "Text extracted cleanly."

        if resolved_name != filename:
            detail = f"Renamed from '{filename}' to avoid overwriting. {detail}".strip()

        record = DocumentRecord(
            doc_id=doc_id,
            filename=resolved_name,
            file_hash=extraction.file_hash,
            page_count=extraction.page_count,
            extracted_pages=len(extraction.documents),
            ocr_pages=extraction.ocr_pages,
            chunk_count=len(chunks),
            status=status,
            status_detail=detail,
            warnings=extraction.warnings,
            chunks=chunks,
            raw_bytes=raw_bytes,
        )
        self.records[doc_id] = record
        self._retriever = None
        return record, "added"

    def remove_document(self, doc_id: str) -> bool:
        """Remove a single document from metadata, FAISS, and BM25."""
        record = self.records.pop(doc_id, None)
        if record is None:
            return False

        if not self.records:
            self.vector_store = None
            self._retriever = None
            return True

        chunk_ids = [c.metadata["chunk_id"] for c in record.chunks if "chunk_id" in c.metadata]
        if self.vector_store is not None and chunk_ids:
            try:
                self.vector_store.delete(chunk_ids)
            except Exception:
                # Fallback: rebuild FAISS from remaining chunks if delete isn't supported
                remaining = self.all_chunks
                if remaining:
                    embeddings = get_embeddings()
                    rem_ids = [c.metadata["chunk_id"] for c in remaining]
                    self.vector_store = FAISS.from_documents(remaining, embeddings, ids=rem_ids)
                else:
                    self.vector_store = None

        self._retriever = None
        return True

    def reindex_all(
        self,
        *,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
        enable_ocr: bool = True,
        api_key: Optional[str] = None,
    ) -> int:
        """Re-extract (if raw_bytes available), re-chunk, and rebuild FAISS + BM25."""
        if chunk_size is not None:
            self.chunk_size = chunk_size
        if chunk_overlap is not None:
            self.chunk_overlap = chunk_overlap

        if not self.records:
            return 0

        old_records = list(self.records.values())
        self.records.clear()
        self.vector_store = None
        self._retriever = None

        reindexed = 0
        for rec in old_records:
            if rec.raw_bytes:
                self.add_pdf_bytes(
                    rec.raw_bytes,
                    rec.filename,
                    enable_ocr=enable_ocr,
                    api_key=api_key,
                )
                reindexed += 1
        return reindexed

    def clear(self) -> None:
        """Remove all documents and reset vector/BM25 indices."""
        self.records.clear()
        self.vector_store = None
        self._retriever = None
