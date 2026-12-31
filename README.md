# 📚 DocuQuery AI – Multi-Document RAG Question Answering System

DocuQuery AI is a production-oriented **Retrieval-Augmented Generation (RAG)** application for querying, verifying, and summarizing multiple PDF documents. Built with **Python**, **Streamlit**, **LangChain**, **FAISS**, **BM25**, **PyMuPDF + Tesseract OCR**, and the **Google GenAI SDK (`gemini-3.5-flash-lite`)**.

**Live Application:** https://docuquery-ai-maiajjvl7xigyscqeykqq8.streamlit.app/  
**GitHub Repository:** https://github.com/vaishnavyewale39/docuquery-ai

---

## 1. Problem Statement

Static keyword search misses conceptual meaning, while naive LLM chatbots hallucinate answers without verifiable citations. Furthermore, real-world PDFs often contain scanned pages without selectable text, and re-uploading documents in basic prototypes frequently wipes out existing vector indices.

DocuQuery AI solves these challenges by combining **hybrid retrieval (FAISS + BM25)**, **relevance-threshold filtering**, **selective OCR**, **incremental document management**, **page-level source verification**, and **automated RAG evaluation**.

---

## 2. Key Features

- **Gemini 3.5 Flash Lite Integration:** Uses the official `google-genai` SDK (Interactions API) with configurable model selection, exponential-backoff retries, and sanitized error handling.
- **Hybrid Retrieval (FAISS + BM25):** Combines dense semantic search (`gemini-embedding-001` + FAISS) with lexical keyword search (`rank-bm25`) using Reciprocal Rank Fusion (RRF) and configurable `top_k` / relevance thresholds.
- **Hallucination & Prompt-Injection Defense:** Instructs Gemini to treat PDF text strictly as untrusted reference data and return a standardized abstention message when evidence is insufficient.
- **Selective OCR for Scanned PDFs:** Extracts native text via PyPDF/PyMuPDF first, and runs PyMuPDF rendering (200 DPI) + Tesseract OCR only on pages with little or no selectable text.
- **Incremental Document Workspace:** Add, inspect, re-index, or remove individual PDFs without wiping other indexed documents; detects duplicate content hashes to avoid redundant embedding calls.
- **Source Verification:** Displays visually separated, expandable source cards with document filename, page number, extraction method (`Text` / `OCR`), and semantic/BM25/hybrid scores.
- **Batched Hierarchical Summarization:** Summarizes large multi-document corpora via character-bounded map-reduce with content-hash caching and Markdown export.
- **RAG Evaluation Suite:** Includes a 24-question benchmark (`evaluation/test_questions.json`) measuring Retrieval Hit Rate, Mean Reciprocal Rank (MRR), Source Correctness, Answer Relevance, and Faithfulness.

---

## 3. Technology Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend / UI** | Streamlit |
| **LLM Generation** | Google GenAI SDK (`gemini-3.5-flash-lite` via Interactions API) |
| **Embeddings** | `gemini-embedding-001` via `langchain-google-genai` |
| **Vector Store** | FAISS (`faiss-cpu`) |
| **Lexical Search** | BM25 (`rank-bm25`) |
| **PDF & OCR** | `pypdf`, `pymupdf`, `pytesseract`, `Pillow` |
| **Chunking & Orchestration** | `langchain-text-splitters`, `langchain-core`, `langchain-community` |
| **Testing** | `pytest` |

---

## 4. System Architecture & RAG Workflow

```text
DocuQuery/
├── app.py                        # Multi-tab Streamlit dashboard
├── rag_engine.py                 # RAG orchestration & backward-compatible API
├── requirements.txt              # Python dependencies
├── packages.txt                  # System dependencies for Streamlit Cloud (Tesseract)
├── .env.example                  # Local environment template
├── .streamlit/
│   └── secrets.toml.example      # Streamlit Cloud secrets template
├── modules/
│   ├── gemini_client.py          # Google GenAI Interactions API + error handling
│   ├── document_processor.py     # PDF validation, extraction, selective OCR, chunking
│   ├── document_manager.py       # Incremental FAISS + BM25 workspace state
│   ├── retrieval.py              # HybridRetriever (FAISS + BM25 + RRF + filtering)
│   ├── summarizer.py             # Batched map-reduce summarization + caching
│   └── evaluation.py             # RAG evaluation runner & metrics
├── evaluation/
│   └── test_questions.json       # 24-question benchmark dataset + corpus
└── tests/                        # Automated unit & integration tests
```

### RAG Pipeline Flow

```text
User Question
   └─▶ Query Processing
         └─▶ Hybrid Retrieval (FAISS Semantic + BM25 Keyword + RRF)
               └─▶ Relevance Threshold Filtering
                     ├─▶ [Below Threshold] ─▶ Safe Abstention Response
                     └─▶ [Relevant] ─▶ Context Construction (Untrusted Data Framing)
                                           └─▶ Gemini 3.5 Flash Lite (Interactions API)
                                                 └─▶ Grounded Answer + Source Verification
```

---

## 5. Installation & Environment Configuration

### Prerequisites
- **Python 3.10+** (tested on Python 3.13)
- **Google Gemini API Key** from [Google AI Studio](https://aistudio.google.com/apikey)
- **Tesseract OCR** (optional, only required for scanned image-only PDFs):
  - **Windows:** Install from [UB-Mannheim Tesseract](https://github.com/UB-Mannheim/tesseract/wiki)
  - **Linux / Streamlit Cloud:** Handled automatically via `packages.txt` (`tesseract-ocr`, `tesseract-ocr-eng`)

### Local Setup

```bash
git clone https://github.com/vaishnavyewale39/docuquery-ai.git
cd docuquery-ai

python -m venv venv
# Windows PowerShell:
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
```

Create your local `.env` file from the template:

```bash
cp .env.example .env
```

Edit `.env` and add your API key:

```env
GOOGLE_API_KEY=your_actual_google_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_EMBEDDING_MODEL=gemini-embedding-001
```

---

## 6. Running Locally & Using the Application

```bash
streamlit run app.py
```

1. **Dashboard:** View workspace metrics (PDFs, pages, chunks, OCR status) and test Gemini API connectivity.
2. **Document Workspace:** Upload multiple PDFs, index them incrementally, inspect per-file status, remove individual PDFs, or re-index.
3. **AI Chat:** Tune `Top-K`, `Relevance Threshold`, and `Semantic vs. BM25` weights in the sidebar, ask questions, and inspect expandable source passages.
4. **PDF Summarizer:** Select specific or all indexed documents, generate a 5-section structured summary, and download it as `.md`.
5. **Evaluation:** Run the 24-question RAG benchmark and inspect measured retrieval and generation metrics.

---

## 7. Evaluation Methodology

The evaluation suite (`modules/evaluation.py` + `evaluation/test_questions.json`) tests 24 questions across factual lookup, technical configuration, OCR/security rules, and 2 unanswerable out-of-scope questions:

- **Retrieval Hit Rate & MRR:** Checks whether the expected `(document, page)` appears in the top-K hybrid results.
- **Source Correctness:** Verifies accurate citation (or proper abstention for unanswerable queries).
- **Answer Relevance & Faithfulness:** Scored via Gemini LLM-as-judge (with deterministic lexical F1 fallback).

*Run locally via CLI:*

```bash
python -m modules.evaluation --max-questions 10
```

---

## 8. Limitations & Future Improvements

### Limitations
- In-memory workspace state resets when the browser session restarts (no external persistent database).
- OCR on scanned PDFs requires the system `tesseract-ocr` binary (`packages.txt` on Streamlit Cloud).
- Free-tier Gemini API keys are subject to rate limits on large batch uploads.

### Future Improvements
- Persistent vector storage (e.g., Qdrant/Chroma or saved FAISS snapshots per user workspace).
- Cross-encoder reranking stage for even higher precision on large multi-document collections.
- Multi-turn conversational query rewriting for follow-up questions.
