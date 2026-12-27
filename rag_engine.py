
import os
import streamlit as st
from dotenv import load_dotenv
from pypdf import PdfReader

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_google_genai import (
    ChatGoogleGenerativeAI,
    GoogleGenerativeAIEmbeddings
)

from langchain_community.vectorstores import FAISS


# Load environment variables
load_dotenv()


# Get Google API Key
API_KEY = (
    os.getenv("GOOGLE_API_KEY")
    or st.secrets.get("GOOGLE_API_KEY", None)
)

if not API_KEY:
    raise ValueError("Google API key is missing.")


# Initialize Google Gemini Embeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=API_KEY
)


# Initialize Gemini Chat Model
model = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    google_api_key=API_KEY
)


# --------------------------------
# 1. Extract Text from PDF
# --------------------------------

def extract_pdf(uploaded_file):

    reader = PdfReader(uploaded_file)

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():

            documents.append(
                Document(
                    page_content=text,
                    metadata={"page": page_number}
                )
            )

    return documents


# --------------------------------
# 2. Split Documents into Chunks
# --------------------------------

def split_documents(documents):

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(documents)

    return chunks


# --------------------------------
# 3. Create FAISS Vector Store
# --------------------------------

def create_vector_store(chunks):

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_store


# --------------------------------
# 4. Ask Questions About PDF
# --------------------------------

def ask_question(vector_store, query):

    # Find relevant documents
    relevant_docs = vector_store.similarity_search(
        query,
        k=4
    )

    # Prepare context from retrieved documents
    context = "\n\n".join(
        [
            f"Page {doc.metadata['page']}:\n{doc.page_content}"
            for doc in relevant_docs
        ]
    )

    # Prepare prompt
    prompt = f"""
    You are DocuQuery AI, a document question-answering assistant.

    Answer using ONLY the information in the context below.

    If the answer is not present in the context,
    clearly say that the uploaded document does not
    contain enough information to answer.

    Do not invent facts or page numbers.

    CONTEXT:
    {context}

    QUESTION:
    {query}

    Provide a clear and simple answer.
    """

    # Generate answer using Gemini
    response = model.invoke(prompt)

    # Convert response into normal text
    if isinstance(response.content, list):

        answer = "\n".join(
            block["text"]
            for block in response.content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    else:
        answer = response.content

    # Get source page numbers
    pages = sorted(
        set(
            doc.metadata["page"]
            for doc in relevant_docs
        )
    )

    # Return answer and source pages
    return answer, pages
