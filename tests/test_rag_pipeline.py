"""Integration tests for Gemini client error handling, DocumentManager, and RAG pipeline."""

from __future__ import annotations

import os
import pymupdf as fitz
import pytest

from modules.document_manager import DocumentManager
from modules.gemini_client import (
    GeminiConfigurationError,
    GeminiModelNotFoundError,
    generate_text,
    test_connection as check_gemini_connection,
)
from rag_engine import INSUFFICIENT_INFO_MESSAGE, ask_question_hybrid, summarize_documents


def _make_pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text, fontsize=12)
    data = doc.tobytes()
    doc.close()
    return data


def test_missing_api_key_raises_clean_error(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "")
    # Bypass st.secrets fallback by passing explicit empty override
    with pytest.raises(GeminiConfigurationError, match="not configured"):
        generate_text("Hello", api_key="your_google_api_key_here")


def test_invalid_api_key_does_not_leak_key():
    fake_key = "AIzaSyFakeSecretKey1234567890"
    with pytest.raises(GeminiConfigurationError) as exc_info:
        generate_text("Say OK", api_key=fake_key, max_retries=0)
    assert fake_key not in str(exc_info.value)


def test_live_gemini_connection_and_rag_flow():
    if not os.getenv("GOOGLE_API_KEY"):
        from dotenv import load_dotenv
        load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        pytest.skip("GOOGLE_API_KEY not configured for live integration test.")

    conn = check_gemini_connection()
    assert conn["ok"] is True
    assert conn["model"] == "gemini-3.5-flash-lite"

    # Test incremental DocumentManager add + remove
    mgr = DocumentManager()
    pdf1 = _make_pdf(
        "DocuQuery AI uses gemini-3.5-flash-lite for grounded question answering and "
        "FAISS with BM25 for hybrid document retrieval."
    )
    pdf2 = _make_pdf(
        "Project Apollo launched in 1969 and landed astronauts on the Moon."
    )

    rec1, act1 = mgr.add_pdf_bytes(pdf1, "docuquery.pdf", enable_ocr=False)
    rec2, act2 = mgr.add_pdf_bytes(pdf2, "apollo.pdf", enable_ocr=False)
    assert act1 == "added" and act2 == "added"
    assert mgr.total_documents == 2

    # Duplicate upload should be skipped without re-embedding
    _, act_dup = mgr.add_pdf_bytes(pdf1, "docuquery.pdf", enable_ocr=False)
    assert act_dup == "skipped_duplicate"

    # Grounded Q&A
    retriever = mgr.get_retriever()
    assert retriever is not None
    answer, sources = ask_question_hybrid(retriever, "Which model does DocuQuery AI use?")
    assert "gemini-3.5-flash-lite" in answer.lower()
    assert len(sources) >= 1
    assert any(s["document"] == "docuquery.pdf" for s in sources)

    # Unanswerable query -> abstention
    ans_unknown, src_unknown = ask_question_hybrid(
        retriever, "What is the secret Wi-Fi password of Mars Base Alpha?"
    )
    assert ans_unknown == INSUFFICIENT_INFO_MESSAGE
    assert src_unknown == []

    # Remove one document without losing the other
    assert mgr.remove_document(rec2.doc_id) is True
    assert mgr.total_documents == 1
    assert rec1.doc_id in mgr.records

    # Summarization
    summary = summarize_documents(mgr.all_chunks)
    assert "Document Overview" in summary
