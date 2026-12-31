"""DocuQuery AI - Multi-Document RAG Assistant Dashboard."""

from __future__ import annotations

import json
import streamlit as st

from modules.document_manager import DocumentManager
from modules.document_processor import DocumentProcessingError, is_tesseract_available
from modules.evaluation import load_evaluation_dataset, report_to_dict, run_evaluation
from modules.gemini_client import (
    GeminiError,
    get_generation_model,
    test_connection,
)
from modules.retrieval import RetrievalConfig
from rag_engine import (
    INSUFFICIENT_INFO_MESSAGE,
    ask_question_hybrid,
    summarize_documents,
)

# --------------------------------
# PAGE CONFIGURATION & STYLING
# --------------------------------

st.set_page_config(
    page_title="DocuQuery AI",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .dq-hero {
        padding: 1.1rem 1.4rem;
        border-radius: 12px;
        border: 1px solid rgba(128, 128, 128, 0.22);
        background: linear-gradient(135deg, rgba(59,130,246,0.08), rgba(16,185,129,0.06));
        margin-bottom: 1rem;
    }
    .dq-hero h1 {
        margin: 0 0 0.25rem 0;
        font-size: 1.9rem;
    }
    .dq-hero p {
        margin: 0;
        opacity: 0.86;
    }
    .dq-source-box {
        padding: 0.75rem 1rem;
        border-radius: 8px;
        border-left: 4px solid #3b82f6;
        background-color: rgba(59, 130, 246, 0.06);
        margin-top: 0.5rem;
    }
    .dq-badge {
        display: inline-block;
        padding: 0.15rem 0.5rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(128,128,128,0.28);
        margin-right: 0.35rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------
# SESSION STATE INITIALIZATION
# --------------------------------

if "doc_manager" not in st.session_state:
    st.session_state.doc_manager = DocumentManager()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "summary" not in st.session_state:
    st.session_state.summary = None

if "last_processing_status" not in st.session_state:
    st.session_state.last_processing_status = "Idle (no documents processed yet)"

if "eval_report" not in st.session_state:
    st.session_state.eval_report = None

if "gemini_status" not in st.session_state:
    st.session_state.gemini_status = None

doc_manager: DocumentManager = st.session_state.doc_manager


# --------------------------------
# HEADER
# --------------------------------

st.markdown(
    """
    <div class="dq-hero">
        <h1>📚 DocuQuery AI</h1>
        <p>Multi-Document RAG Assistant with Hybrid Search (FAISS + BM25), Selective OCR, Source Verification &amp; Evaluation</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------
# SIDEBAR: SETTINGS & QUICK STATS
# --------------------------------

with st.sidebar:
    st.header("⚙️ Configuration")

    active_model = get_generation_model()
    st.caption(f"Generation Model: `{active_model}`")

    ocr_ready = is_tesseract_available()
    enable_ocr = st.toggle(
        "Enable OCR for scanned PDFs",
        value=ocr_ready,
        help="Applies Tesseract OCR only on pages without selectable text.",
    )
    if enable_ocr and not ocr_ready:
        st.warning(
            "Tesseract OCR binary not detected on this system. "
            "Scanned pages without selectable text will be skipped."
        )

    st.subheader("🔎 Retrieval Settings")
    top_k = st.slider("Top-K Passages", min_value=1, max_value=10, value=5)
    min_relevance = st.slider(
        "Relevance Threshold",
        min_value=0.0,
        max_value=0.80,
        value=0.20,
        step=0.05,
        help="Rejects weak matches to prevent unsupported answers.",
    )
    semantic_weight = st.slider(
        "Semantic vs. BM25 Weight",
        min_value=0.0,
        max_value=1.0,
        value=0.65,
        step=0.05,
        help="1.0 = FAISS semantic only, 0.0 = BM25 keyword only.",
    )
    bm25_weight = round(1.0 - semantic_weight, 2)

    st.divider()
    st.subheader("🔌 Gemini Connectivity")
    if st.button("Test Gemini API", use_container_width=True):
        with st.spinner("Testing Gemini API connection..."):
            try:
                res = test_connection()
                st.session_state.gemini_status = (True, f"Connected ({res['model']})")
            except GeminiError as exc:
                st.session_state.gemini_status = (False, str(exc))
            except Exception as exc:
                st.session_state.gemini_status = (False, f"Connection check failed: {exc}")

    if st.session_state.gemini_status is not None:
        ok, msg = st.session_state.gemini_status
        if ok:
            st.success(msg)
        else:
            st.error(msg)

    st.divider()
    st.subheader("📊 Workspace Snapshot")
    st.metric("Indexed PDFs", doc_manager.total_documents)
    st.metric("Total Pages", doc_manager.total_pages)
    st.metric("Indexed Chunks", doc_manager.total_chunks)


retrieval_cfg = RetrievalConfig(
    top_k=top_k,
    semantic_weight=semantic_weight,
    bm25_weight=bm25_weight,
    min_relevance_score=min_relevance,
)


# --------------------------------
# MAIN NAVIGATION TABS
# --------------------------------

tab_dashboard, tab_workspace, tab_chat, tab_summarizer, tab_eval = st.tabs(
    [
        "📊 Dashboard",
        "📂 Document Workspace",
        "💬 AI Chat",
        "📝 PDF Summarizer",
        "🧪 Evaluation",
    ]
)


# --------------------------------
# TAB 1: DASHBOARD
# --------------------------------

with tab_dashboard:
    st.subheader("System Overview")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Uploaded PDFs", doc_manager.total_documents)
    col2.metric("Total Pages", doc_manager.total_pages)
    col3.metric("Indexed Chunks", doc_manager.total_chunks)
    col4.metric("OCR Engine", "Ready" if ocr_ready else "Unavailable")

    st.info(f"**Processing Status:** {st.session_state.last_processing_status}")

    if doc_manager.total_documents == 0:
        st.markdown(
            "### Getting Started\n"
            "1. Open the **Document Workspace** tab and upload one or more PDF files.\n"
            "2. Click **Index Uploaded PDFs** to extract text (with automatic OCR for scanned pages) and build the hybrid FAISS + BM25 index.\n"
            "3. Switch to **AI Chat** to ask grounded questions with page-level source verification, or **PDF Summarizer** for structured summaries."
        )
    else:
        st.subheader("Indexed Library Summary")
        for rec in doc_manager.records.values():
            st.markdown(
                f"- **{rec.filename}** — {rec.page_count} page(s), {rec.chunk_count} chunk(s) · `{rec.status}`"
            )


# --------------------------------
# TAB 2: DOCUMENT WORKSPACE
# --------------------------------

with tab_workspace:
    st.subheader("Upload & Manage PDF Documents")

    uploaded_files = st.file_uploader(
        "Upload one or more PDF documents (max 50 MB each)",
        type=["pdf"],
        accept_multiple_files=True,
        key="workspace_uploader",
    )

    col_idx, col_reidx, col_clear = st.columns([2, 1, 1])

    with col_idx:
        if st.button("🚀 Index Uploaded PDFs", use_container_width=True, type="primary"):
            if not uploaded_files:
                st.warning("Please select at least one PDF file to upload.")
            else:
                progress_bar = st.progress(0.0, text="Starting document processing...")
                added_count = 0
                skipped_count = 0
                errors: list[str] = []
                warnings: list[str] = []

                total_files = len(uploaded_files)
                for idx, pdf_file in enumerate(uploaded_files, start=1):
                    try:
                        pdf_file.seek(0)
                        raw_bytes = pdf_file.read()

                        def _on_progress(cur_p: int, tot_p: int, msg: str) -> None:
                            overall = ((idx - 1) + (cur_p / max(tot_p, 1))) / total_files
                            progress_bar.progress(min(overall, 0.99), text=msg)

                        record, action = doc_manager.add_pdf_bytes(
                            raw_bytes,
                            pdf_file.name,
                            enable_ocr=enable_ocr,
                            progress_callback=_on_progress,
                        )
                        if action == "skipped_duplicate":
                            skipped_count += 1
                        else:
                            added_count += 1
                            warnings.extend(record.warnings)
                    except (DocumentProcessingError, GeminiError) as exc:
                        errors.append(f"{pdf_file.name}: {exc}")
                    except Exception as exc:
                        errors.append(f"{pdf_file.name}: Unexpected error ({exc})")

                progress_bar.progress(1.0, text="Processing complete.")
                status_msg = f"Added {added_count} document(s)"
                if skipped_count:
                    status_msg += f", skipped {skipped_count} identical duplicate(s)"
                if errors:
                    status_msg += f", {len(errors)} failed"
                st.session_state.last_processing_status = status_msg

                if added_count > 0:
                    st.session_state.summary = None
                    st.success(status_msg)
                elif skipped_count > 0 and not errors:
                    st.info(status_msg)

                for warn in warnings:
                    st.warning(warn)
                for err in errors:
                    st.error(err)

    with col_reidx:
        if st.button("🔄 Re-index All", use_container_width=True, disabled=doc_manager.total_documents == 0):
            with st.spinner("Re-indexing all documents..."):
                try:
                    count = doc_manager.reindex_all(enable_ocr=enable_ocr)
                    st.session_state.last_processing_status = f"Re-indexed {count} document(s)"
                    st.session_state.summary = None
                    st.success(f"Re-indexed {count} document(s).")
                except (DocumentProcessingError, GeminiError) as exc:
                    st.error(str(exc))

    with col_clear:
        if st.button("🗑️ Clear Workspace", use_container_width=True, disabled=doc_manager.total_documents == 0):
            doc_manager.clear()
            st.session_state.messages = []
            st.session_state.summary = None
            st.session_state.last_processing_status = "Workspace cleared"
            st.rerun()

    st.divider()
    st.subheader("Indexed Documents")

    if doc_manager.total_documents == 0:
        st.info("No documents are currently indexed.")
    else:
        for doc_id, rec in list(doc_manager.records.items()):
            with st.container(border=True):
                c1, c2, c3, c4, c5 = st.columns([3, 1, 1, 2, 1])
                c1.markdown(f"**📄 {rec.filename}**")
                c2.caption(f"Pages: **{rec.page_count}**")
                c3.caption(f"Chunks: **{rec.chunk_count}**")
                c4.caption(f"Status: **{rec.status}**")
                if c5.button("Remove", key=f"rm_{doc_id}", use_container_width=True):
                    doc_manager.remove_document(doc_id)
                    st.session_state.summary = None
                    st.session_state.last_processing_status = f"Removed '{rec.filename}'"
                    st.rerun()
                if rec.status_detail:
                    st.caption(rec.status_detail)


# --------------------------------
# TAB 3: AI CHAT
# --------------------------------

def _render_sources(sources: list[dict]) -> None:
    st.markdown("#### 🔍 Source Verification")
    if not sources:
        st.info("No sufficiently relevant source passages were found in the indexed documents.")
        return

    for idx, source in enumerate(sources, start=1):
        method_label = "OCR" if source.get("extraction_method") == "ocr" else "Text"
        score_label = f"Hybrid: {source.get('hybrid_score', 0):.2f}"
        header = (
            f"Source {idx}: 📄 {source['document']} — Page {source['page']} "
            f"({method_label} · {score_label})"
        )
        with st.expander(header):
            st.markdown(
                f"<span class='dq-badge'>Semantic: {source.get('semantic_score', 0):.2f}</span>"
                f"<span class='dq-badge'>BM25: {source.get('bm25_score', 0):.2f}</span>"
                f"<span class='dq-badge'>Method: {method_label}</span>",
                unsafe_allow_html=True,
            )
            st.markdown("**Retrieved Passage:**")
            st.markdown(
                f"<div class='dq-source-box'>{source['content']}</div>",
                unsafe_allow_html=True,
            )


with tab_chat:
    st.subheader("Ask Questions Across Your Documents")

    retriever = doc_manager.get_retriever()
    if retriever is None:
        st.info("Upload and index at least one PDF in the **Document Workspace** tab to start chatting.")
    else:
        st.success(
            f"{doc_manager.total_documents} document(s) · {doc_manager.total_chunks} chunk(s) ready for hybrid search."
        )

        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant":
                    _render_sources(message.get("sources", []))

        question = st.chat_input("Ask a question about your uploaded PDFs...")
        if question:
            st.session_state.messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)

            with st.chat_message("assistant"):
                with st.spinner("Running hybrid retrieval and generating grounded answer..."):
                    try:
                        answer, sources = ask_question_hybrid(
                            retriever,
                            question,
                            retrieval_config=retrieval_cfg,
                        )
                        st.markdown(answer)
                        _render_sources(sources)

                        st.session_state.messages.append(
                            {
                                "role": "assistant",
                                "content": answer,
                                "sources": sources,
                            }
                        )
                    except GeminiError as exc:
                        st.error(f"Unable to generate answer: {exc}")
                    except Exception as exc:
                        st.error(f"Unexpected error during question answering: {exc}")


# --------------------------------
# TAB 4: PDF SUMMARIZER
# --------------------------------

with tab_summarizer:
    st.subheader("Structured PDF Summarizer")
    st.write("Generate a structured Markdown summary using batched hierarchical map-reduce.")

    if doc_manager.total_documents == 0:
        st.info("Upload and index PDFs in **Document Workspace** before generating a summary.")
    else:
        doc_options = {rec.filename: doc_id for doc_id, rec in doc_manager.records.items()}
        selected_names = st.multiselect(
            "Select documents to summarize",
            options=list(doc_options.keys()),
            default=list(doc_options.keys()),
        )

        if st.button("✨ Generate Structured Summary", use_container_width=True, type="primary"):
            if not selected_names:
                st.warning("Select at least one document to summarize.")
            else:
                selected_chunks = []
                for name in selected_names:
                    rec = doc_manager.records[doc_options[name]]
                    selected_chunks.extend(rec.chunks)

                prog = st.progress(0.0, text="Preparing document batches...")
                try:
                    def _sum_progress(step: int, total: int, msg: str) -> None:
                        prog.progress(min(step / max(total, 1), 1.0), text=msg)

                    summary = summarize_documents(
                        selected_chunks,
                        progress_callback=_sum_progress,
                    )
                    prog.progress(1.0, text="Summary ready.")
                    st.session_state.summary = summary
                except GeminiError as exc:
                    prog.empty()
                    st.error(f"Summary generation failed: {exc}")
                except Exception as exc:
                    prog.empty()
                    st.error(f"Unexpected summarization error: {exc}")

        if st.session_state.summary:
            st.divider()
            st.markdown(st.session_state.summary)
            st.download_button(
                label="⬇️ Download Summary (Markdown)",
                data=st.session_state.summary,
                file_name="docuquery_summary.md",
                mime="text/markdown",
                use_container_width=True,
            )


# --------------------------------
# TAB 5: EVALUATION
# --------------------------------

with tab_eval:
    st.subheader("RAG Evaluation Suite")
    st.write(
        "Measure actual retrieval quality, source correctness, answer relevance, and faithfulness "
        "on the 24-question benchmark dataset (`evaluation/test_questions.json`)."
    )

    try:
        dataset_preview = load_evaluation_dataset()
        total_ds_questions = len(dataset_preview.get("questions", []))
    except Exception as exc:
        dataset_preview = None
        total_ds_questions = 0
        st.error(f"Could not load evaluation dataset: {exc}")

    if dataset_preview:
        col_e1, col_e2 = st.columns([2, 1])
        with col_e1:
            eval_limit = st.slider(
                "Number of benchmark questions to run",
                min_value=1,
                max_value=total_ds_questions,
                value=min(10, total_ds_questions),
            )
        with col_e2:
            use_judge = st.toggle(
                "Use Gemini LLM Judge",
                value=True,
                help="Scores relevance and faithfulness using Gemini; turn off for fast lexical scoring.",
            )

        if st.button("🧪 Run Evaluation Benchmark", use_container_width=True, type="primary"):
            eval_prog = st.progress(0.0, text="Initializing evaluation corpus...")
            try:
                def _eval_progress(step: int, total: int, msg: str) -> None:
                    eval_prog.progress(min(step / max(total, 1), 1.0), text=msg)

                report = run_evaluation(
                    retrieval_config=retrieval_cfg,
                    max_questions=eval_limit,
                    use_llm_judge=use_judge,
                    progress_callback=_eval_progress,
                )
                eval_prog.progress(1.0, text="Evaluation complete.")
                st.session_state.eval_report = report
            except GeminiError as exc:
                eval_prog.empty()
                st.error(f"Evaluation failed: {exc}")
            except Exception as exc:
                eval_prog.empty()
                st.error(f"Unexpected evaluation error: {exc}")

    if st.session_state.eval_report is None:
        st.info("Status: **Untested** — Click **Run Evaluation Benchmark** to compute measured results.")
    else:
        rep = st.session_state.eval_report
        st.success(
            f"Measured on **{rep.total_questions}** question(s) using `{rep.model_name}` "
            f"at {rep.timestamp_utc} (Judge: {'Gemini' if rep.used_llm_judge else 'Lexical F1'})"
        )
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Retrieval Hit Rate", f"{rep.retrieval_hit_rate * 100:.1f}%")
        m2.metric("Mean Reciprocal Rank", f"{rep.mean_reciprocal_rank:.3f}")
        m3.metric("Source Correctness", f"{rep.source_correctness_rate * 100:.1f}%")
        m4.metric("Answer Relevance", f"{rep.mean_answer_relevance * 100:.1f}%")
        m5.metric("Answer Faithfulness", f"{rep.mean_answer_faithfulness * 100:.1f}%")

        rep_json = json.dumps(report_to_dict(rep), indent=2)
        st.download_button(
            label="⬇️ Download Evaluation Report (JSON)",
            data=rep_json,
            file_name="docuquery_evaluation_report.json",
            mime="application/json",
            use_container_width=True,
        )

        with st.expander("Inspect Per-Question Results"):
            for item in rep.results:
                badge = "✅" if item.source_correct else "❌"
                st.markdown(
                    f"**{badge} {item.id}: {item.question}**  \n"
                    f"- Expected Source: `{item.relevant_document}` (p.{item.relevant_page}) | "
                    f"Retrieved: `{', '.join(item.retrieved_sources) or 'None'}`  \n"
                    f"- Relevance: `{item.answer_relevance:.2f}` | Faithfulness: `{item.answer_faithfulness:.2f}`  \n"
                    f"- Generated Answer: {item.generated_answer}"
                )
                st.divider()
