"""PDF validation, text extraction, selective OCR, and chunking."""

from __future__ import annotations

import hashlib
import io
import shutil
from dataclasses import dataclass, field
from typing import Callable, Optional

import pymupdf as fitz
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from PIL import Image
from pypdf import PdfReader
from pypdf.errors import PdfReadError

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None  # type: ignore[assignment]

MAX_FILE_SIZE_MB = 50
MIN_TEXT_CHARS_FOR_NATIVE = 40
OCR_DPI = 200


class DocumentProcessingError(Exception):
    """Raised when a PDF fails validation or cannot be parsed."""


@dataclass
class ExtractionResult:
    """Result of extracting text (and optional OCR) from a PDF."""

    filename: str
    file_hash: str
    page_count: int
    documents: list[Document] = field(default_factory=list)
    ocr_pages: list[int] = field(default_factory=list)
    ocr_failed_pages: list[int] = field(default_factory=list)
    empty_pages: list[int] = field(default_factory=list)
    ocr_available: bool = True
    warnings: list[str] = field(default_factory=list)


def is_tesseract_available() -> bool:
    """Return True if pytesseract and the tesseract binary are available."""
    if pytesseract is None:
        return False
    if shutil.which("tesseract") is not None:
        return True
    # Common Windows install locations
    for candidate in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
    ):
        if shutil.which(candidate) or _file_exists(candidate):
            pytesseract.pytesseract.tesseract_cmd = candidate
            return True
    return False


def _file_exists(path: str) -> bool:
    import os

    return os.path.isfile(path)


def validate_pdf_bytes(
    filename: str,
    raw_bytes: bytes,
    max_size_mb: int = MAX_FILE_SIZE_MB,
) -> None:
    """Validate filename extension, size limit, and PDF header signature."""
    if not filename or not filename.lower().endswith(".pdf"):
        raise DocumentProcessingError(
            f"Unsupported file type for '{filename}'. Only .pdf files are allowed."
        )

    if not raw_bytes:
        raise DocumentProcessingError(f"'{filename}' is empty (0 bytes).")

    max_bytes = max_size_mb * 1024 * 1024
    if len(raw_bytes) > max_bytes:
        size_mb = len(raw_bytes) / (1024 * 1024)
        raise DocumentProcessingError(
            f"'{filename}' is {size_mb:.1f} MB, exceeding the {max_size_mb} MB limit."
        )

    if not raw_bytes.lstrip()[:5].startswith(b"%PDF-"):
        raise DocumentProcessingError(
            f"'{filename}' does not appear to be a valid PDF file."
        )


def compute_file_hash(raw_bytes: bytes) -> str:
    """Return SHA-256 hex digest of file bytes."""
    return hashlib.sha256(raw_bytes).hexdigest()


def _ocr_page_with_pymupdf(
    fitz_doc: fitz.Document,
    page_index: int,
    dpi: int = OCR_DPI,
) -> str:
    """Render a single PDF page to an image and run Tesseract OCR."""
    if pytesseract is None:
        raise RuntimeError("pytesseract is not installed.")
    page = fitz_doc.load_page(page_index)
    zoom = dpi / 72.0
    matrix = fitz.Matrix(zoom, zoom)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    image = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(image) or ""


def extract_pdf_bytes(
    raw_bytes: bytes,
    filename: str,
    *,
    enable_ocr: bool = True,
    min_text_chars: int = MIN_TEXT_CHARS_FOR_NATIVE,
    max_size_mb: int = MAX_FILE_SIZE_MB,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> ExtractionResult:
    """Extract text from PDF bytes, applying OCR only on pages with little/no text."""
    validate_pdf_bytes(filename, raw_bytes, max_size_mb=max_size_mb)
    file_hash = compute_file_hash(raw_bytes)

    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        if reader.is_encrypted:
            try:
                decrypt_result = reader.decrypt("")
                if decrypt_result == 0:
                    raise DocumentProcessingError(
                        f"'{filename}' is password-protected and cannot be read."
                    )
            except DocumentProcessingError:
                raise
            except Exception as exc:
                raise DocumentProcessingError(
                    f"'{filename}' is encrypted and could not be unlocked."
                ) from exc
        page_count = len(reader.pages)
    except DocumentProcessingError:
        raise
    except (PdfReadError, Exception) as exc:
        raise DocumentProcessingError(
            f"Could not parse '{filename}'. The PDF may be corrupted or malformed."
        ) from exc

    if page_count == 0:
        raise DocumentProcessingError(f"'{filename}' contains 0 pages.")

    tesseract_ready = is_tesseract_available() if enable_ocr else False
    fitz_doc: Optional[fitz.Document] = None
    documents: list[Document] = []
    ocr_pages: list[int] = []
    ocr_failed_pages: list[int] = []
    empty_pages: list[int] = []
    warnings: list[str] = []

    try:
        for idx, page in enumerate(reader.pages):
            page_number = idx + 1
            if progress_callback:
                progress_callback(page_number, page_count, f"Reading {filename} (page {page_number}/{page_count})")

            try:
                native_text = (page.extract_text() or "").strip()
            except Exception:
                native_text = ""

            # Fallback to PyMuPDF text extraction if pypdf returned very little
            if len(native_text) < min_text_chars:
                try:
                    if fitz_doc is None:
                        fitz_doc = fitz.open(stream=raw_bytes, filetype="pdf")
                    fitz_text = (fitz_doc.load_page(idx).get_text("text") or "").strip()
                    if len(fitz_text) > len(native_text):
                        native_text = fitz_text
                except Exception:
                    pass

            if len(native_text) >= min_text_chars:
                documents.append(
                    Document(
                        page_content=native_text,
                        metadata={
                            "page": page_number,
                            "source": filename,
                            "file_hash": file_hash,
                            "extraction_method": "text",
                        },
                    )
                )
                continue

            # Page has little or no selectable text -> attempt OCR if enabled
            if enable_ocr:
                if not tesseract_ready:
                    ocr_failed_pages.append(page_number)
                    if native_text:
                        documents.append(
                            Document(
                                page_content=native_text,
                                metadata={
                                    "page": page_number,
                                    "source": filename,
                                    "file_hash": file_hash,
                                    "extraction_method": "text",
                                },
                            )
                        )
                    else:
                        empty_pages.append(page_number)
                    continue

                if progress_callback:
                    progress_callback(
                        page_number,
                        page_count,
                        f"Running OCR on {filename} (page {page_number}/{page_count})",
                    )
                try:
                    if fitz_doc is None:
                        fitz_doc = fitz.open(stream=raw_bytes, filetype="pdf")
                    ocr_text = _ocr_page_with_pymupdf(fitz_doc, idx).strip()
                    if ocr_text:
                        ocr_pages.append(page_number)
                        documents.append(
                            Document(
                                page_content=ocr_text,
                                metadata={
                                    "page": page_number,
                                    "source": filename,
                                    "file_hash": file_hash,
                                    "extraction_method": "ocr",
                                },
                            )
                        )
                    elif native_text:
                        documents.append(
                            Document(
                                page_content=native_text,
                                metadata={
                                    "page": page_number,
                                    "source": filename,
                                    "file_hash": file_hash,
                                    "extraction_method": "text",
                                },
                            )
                        )
                    else:
                        empty_pages.append(page_number)
                except Exception:
                    ocr_failed_pages.append(page_number)
                    if native_text:
                        documents.append(
                            Document(
                                page_content=native_text,
                                metadata={
                                    "page": page_number,
                                    "source": filename,
                                    "file_hash": file_hash,
                                    "extraction_method": "text",
                                },
                            )
                        )
                    else:
                        empty_pages.append(page_number)
            else:
                if native_text:
                    documents.append(
                        Document(
                            page_content=native_text,
                            metadata={
                                "page": page_number,
                                "source": filename,
                                "file_hash": file_hash,
                                "extraction_method": "text",
                            },
                        )
                    )
                else:
                    empty_pages.append(page_number)
    finally:
        if fitz_doc is not None:
            fitz_doc.close()

    if ocr_failed_pages and not tesseract_ready:
        warnings.append(
            f"OCR skipped on {len(ocr_failed_pages)} scanned page(s) of '{filename}' "
            "because Tesseract OCR is not installed on this system."
        )
    elif ocr_failed_pages:
        warnings.append(
            f"OCR failed on page(s) {ocr_failed_pages} of '{filename}'."
        )

    return ExtractionResult(
        filename=filename,
        file_hash=file_hash,
        page_count=page_count,
        documents=documents,
        ocr_pages=ocr_pages,
        ocr_failed_pages=ocr_failed_pages,
        empty_pages=empty_pages,
        ocr_available=tesseract_ready,
        warnings=warnings,
    )


def extract_pdf(uploaded_file, **kwargs) -> list[Document]:
    """Compatibility helper that extracts Documents from a file-like object."""
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    raw_bytes = uploaded_file.read()
    filename = getattr(uploaded_file, "name", "uploaded.pdf")
    result = extract_pdf_bytes(raw_bytes, filename, **kwargs)
    return result.documents


def split_documents(
    documents: list[Document],
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    doc_id: Optional[str] = None,
) -> list[Document]:
    """Split extracted page Documents into chunks with deterministic chunk_id metadata."""
    if not documents:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)

    for idx, chunk in enumerate(chunks):
        source = chunk.metadata.get("source", "unknown.pdf")
        page = chunk.metadata.get("page", 0)
        file_hash = chunk.metadata.get("file_hash", "")
        prefix = doc_id or (file_hash[:12] if file_hash else source)
        chunk.metadata["chunk_index"] = idx
        chunk.metadata["chunk_id"] = f"{prefix}::p{page}::c{idx}"

    return chunks
