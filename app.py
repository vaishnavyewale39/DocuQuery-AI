
import streamlit as st

from rag_engine import (
    extract_pdf,
    split_documents,
    create_vector_store,
    ask_question,
    summarize_documents
)


# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="DocuQuery AI",
    page_icon="📚",
    layout="wide"
)


# --------------------------------
# SESSION STATE
# --------------------------------

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "messages" not in st.session_state:
    st.session_state.messages = []

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []

if "summary" not in st.session_state:
    st.session_state.summary = None


# --------------------------------
# MAIN HEADER
# --------------------------------

st.title("📚 DocuQuery AI")

st.markdown(
    "### Your Intelligent Multi-Document Assistant"
)

st.write(
    "Upload multiple PDFs, ask questions across documents, "
    "verify AI answers using original passages, "
    "and generate structured summaries."
)


# --------------------------------
# SIDEBAR
# --------------------------------

with st.sidebar:

    st.header("📂 Document Library")

    uploaded_files = st.file_uploader(
        "Upload PDF documents",
        type=["pdf"],
        accept_multiple_files=True
    )

    if st.button(
        "🚀 Process Documents",
        use_container_width=True
    ):

        if uploaded_files:

            try:
                all_documents = []

                with st.spinner("Extracting PDF content..."):

                    for pdf in uploaded_files:

                        pdf.seek(0)

                        documents = extract_pdf(pdf)

                        all_documents.extend(documents)

                if not all_documents:

                    st.error(
                        "No readable text found in the PDFs."
                    )

                else:

                    with st.spinner(
                        "Creating embeddings and indexing documents..."
                    ):

                        chunks = split_documents(all_documents)

                        vector_store = create_vector_store(chunks)

                    st.session_state.vector_store = vector_store

                    st.session_state.chunks = chunks

                    st.session_state.messages = []

                    st.session_state.summary = None

                    st.session_state.indexed_files = [
                        pdf.name for pdf in uploaded_files
                    ]

                    st.success("Documents processed successfully!")

            except Exception as e:

                st.error(f"Processing error: {e}")

        else:

            st.warning("Please upload at least one PDF.")

    st.divider()

    st.subheader("📊 Library Statistics")

    if st.session_state.vector_store is not None:

        st.metric(
            "Documents",
            len(st.session_state.indexed_files)
        )

        st.metric(
            "Text Chunks",
            len(st.session_state.chunks)
        )

        with st.expander("View uploaded documents"):

            for filename in st.session_state.indexed_files:
                st.write(f"📄 {filename}")

    else:

        st.info("No documents indexed yet.")

    st.divider()

    if st.button(
        "🗑️ Clear Workspace",
        use_container_width=True
    ):

        st.session_state.vector_store = None
        st.session_state.chunks = []
        st.session_state.messages = []
        st.session_state.indexed_files = []
        st.session_state.summary = None

        st.rerun()


# --------------------------------
# MAIN APPLICATION TABS
# --------------------------------

tab1, tab2 = st.tabs([
    "💬 Ask Documents",
    "📝 PDF Summarizer"
])


# --------------------------------
# TAB 1: QUESTION ANSWERING
# --------------------------------

with tab1:

    st.header("Ask Your Documents")

    if st.session_state.vector_store is None:

        st.info(
            "Upload and process your PDFs from the sidebar "
            "to start asking questions."
        )

    else:

        st.success(
            f"{len(st.session_state.indexed_files)} "
            "document(s) ready for questions."
        )

        # Display chat history
        for message in st.session_state.messages:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message["role"] == "assistant":

                    for source in message.get("sources", []):

                        with st.expander(
                            f"📄 {source['document']} "
                            f"— Page {source['page']}"
                        ):

                            st.markdown(
                                "**Retrieved passage:**"
                            )

                            st.write(source["content"])

        # Question input
        question = st.chat_input(
            "Ask anything about your uploaded PDFs..."
        )

        if question:

            st.session_state.messages.append({
                "role": "user",
                "content": question
            })

            with st.chat_message("user"):

                st.markdown(question)

            with st.chat_message("assistant"):

                with st.spinner(
                    "Searching documents and generating answer..."
                ):

                    try:

                        answer, sources = ask_question(
                            st.session_state.vector_store,
                            question
                        )

                        st.markdown(answer)

                        st.markdown("### 🔍 Source Verification")

                        for source in sources:

                            with st.expander(
                                f"📄 {source['document']} "
                                f"— Page {source['page']}"
                            ):

                                st.markdown(
                                    "**Retrieved passage:**"
                                )

                                st.write(source["content"])

                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer,
                            "sources": sources
                        })

                    except Exception as e:

                        st.error(
                            f"Unable to generate answer: {e}"
                        )


# --------------------------------
# TAB 2: PDF SUMMARIZER
# --------------------------------

with tab2:

    st.header("AI PDF Summarizer")

    st.write(
        "Generate a structured summary of all "
        "your indexed PDF documents."
    )

    if st.session_state.vector_store is None:

        st.info(
            "Upload and process your PDFs before generating a summary."
        )

    else:

        st.write(
            f"Documents available: "
            f"{len(st.session_state.indexed_files)}"
        )

        if st.button(
            "✨ Generate Summary",
            use_container_width=True
        ):

            try:

                with st.spinner(
                    "Analyzing documents and generating summary..."
                ):

                    summary = summarize_documents(
                        st.session_state.chunks
                    )

                    st.session_state.summary = summary

            except Exception as e:

                st.error(
                    f"Summary generation failed: {e}"
                )

        if st.session_state.summary:

            st.divider()

            st.markdown("## 📖 Document Summary")

            st.markdown(
                st.session_state.summary
            )

            st.download_button(
                label="⬇️ Download Summary",
                data=st.session_state.summary,
                file_name="docuquery_summary.md",
                mime="text/markdown",
                use_container_width=True
            )
