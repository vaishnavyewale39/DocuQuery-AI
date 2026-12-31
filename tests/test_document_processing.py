"""Tests for PDF validation, extraction, selective OCR fallback, and chunking."""

from __future__ import annotations

import pymupdf as fitz
import pytest

from modules.document_processor import (
    DocumentProcessingError,
    extract_pdf_bytes,
    split_documents,
    validate_pdf_bytes,
)


def _make_text_pdf_bytes(pages: list[str]) -> bytes:
    doc = fitz.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def _make_image_only_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    # Draw a rectangle without any text so native extraction returns empty string
    page.draw_rect(fitz.Rect(50, 50, 200, 150), color=(0, 0, 0), fill=(0.9, 0.9, 0.9))
    data = doc.tobytes()
    doc.close()
    return data


def test_validate_rejects_non_pdf_extension():
    with pytest.raises(DocumentProcessingError, match="Only .pdf files"):
        validate_pdf_bytes("notes.txt", b"%PDF-1.4 sample")


def test_validate_rejects_bad_magic_bytes():
    with pytest.raises(DocumentProcessingError, match="valid PDF"):
        validate_pdf_bytes("fake.pdf", b"NOT_A_PDF_HEADER")


def test_validate_rejects_oversized_file():
    with pytest.raises(DocumentProcessingError, match="exceeding"):
        validate_pdf_bytes("big.pdf", b"%PDF-1.4" + b"0" * (2 * 1024 * 1024), max_size_mb=1)


def test_extract_text_pdf_and_split_preserves_metadata():
    pdf_bytes = _make_text_pdf_bytes([
        "Page one discusses Retrieval-Augmented Generation and FAISS indexing in detail.",
        "Page two covers hybrid BM25 search and source verification with page numbers.",
    ])
    res = extract_pdf_bytes(pdf_bytes, "guide.pdf", enable_ocr=False)
    assert res.page_count == 2
    assert len(res.documents) == 2
    assert res.documents[0].metadata["page"] == 1
    assert res.documents[1].metadata["page"] == 2
    assert res.documents[0].metadata["source"] == "guide.pdf"
    assert res.documents[0].metadata["extraction_method"] == "text"

    chunks = split_documents(res.documents, chunk_size=500, chunk_overlap=50, doc_id="doc1")
    assert len(chunks) >= 2
    assert all("chunk_id" in c.metadata for c in chunks)
    assert chunks[0].metadata["source"] == "guide.pdf"


def test_extract_scanned_pdf_handles_missing_tesseract_gracefully():
    pdf_bytes = _make_image_only_pdf_bytes()
    res = extract_pdf_bytes(pdf_bytes, "scanned.pdf", enable_ocr=True)
    assert res.page_count == 1
    # Either OCR ran (if tesseract is installed) or it failed gracefully with a warning
    if res.ocr_available:
        assert len(res.ocr_pages) + len(res.empty_pages) + len(res.ocr_failed_pages) >= 1
    else:
        assert 1 in res.ocr_failed_pages
        assert any("Tesseract OCR" in w for w in res.warnings)
