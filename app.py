import streamlit as st

from rag_engine import (
    extract_pdf,
    split_documents,
    create_vector_store,
    ask_question
)

st.set_page_config(
    page_title="DocuQuery AI",
    page_icon="📚",
    layout="wide"
)

st.title("📚 DocuQuery AI")
st.caption("Your intelligent PDF question-answering assistant.")

# Initialize session state
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar
with st.sidebar:

    st.header("Upload Document")

    uploaded_file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"]
    )

    if st.button("Process PDF", use_container_width=True):

        if uploaded_file is not None:

            try:
                with st.spinner("Processing your PDF..."):

                    documents = extract_pdf(uploaded_file)

                    if not documents:
                        st.error("No extractable text found.")
                    else:
                        chunks = split_documents(documents)

                        st.session_state.vector_store = (
                            create_vector_store(chunks)
                        )

                        st.session_state.messages = []

                        st.success("PDF processed successfully!")

                        st.write(f"Pages extracted: {len(documents)}")
                        st.write(f"Text chunks: {len(chunks)}")

            except Exception as e:
                st.error(f"Processing failed: {e}")

        else:
            st.warning("Please upload a PDF first.")

    st.divider()

    if st.button("Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Main chat area

if st.session_state.vector_store is None:

    st.info("Upload and process a PDF to start asking questions.")

else:

    # Display previous messages
    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Question input
    question = st.chat_input(
        "Ask something about your PDF..."
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner("Finding your answer..."):

                try:
                    answer, pages = ask_question(
                        st.session_state.vector_store,
                        question
                    )

                    st.markdown(answer)

                    st.caption(
                        "Source pages: " +
                        ", ".join(map(str, pages))
                    )

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": (
                            answer +
                            "\n\n**Source pages:** " +
                            ", ".join(map(str, pages))
                        )
                    })

                except Exception as e:
                    st.error(f"Error generating answer: {e}")