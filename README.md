# DocuQuery AI – Intelligent PDF Question Answering

An AI-powered document assistant that allows users to upload PDF files and ask natural-language questions. Built using Retrieval-Augmented Generation (RAG), Gemini AI, and FAISS.

## Features

- PDF text extraction
- Intelligent text chunking
- Semantic search using embeddings
- FAISS vector database
- Context-aware AI responses
- Page-level source references
- Interactive Streamlit interface

## Tech Stack

- Python
- Streamlit
- LangChain
- Google Gemini API
- FAISS
- PyPDF

## How It Works

1. Upload a PDF document.
2. Extract and divide the document into chunks.
3. Generate vector embeddings.
4. Store embeddings in FAISS.
5. Retrieve relevant information based on the question.
6. Generate answers using Gemini AI.
7. Display answers with source page references.

## Installation

```bash
git clone YOUR_REPOSITORY_URL
cd docuquery-ai

python -m venv venv
pip install -r requirements.txt
```

Configure your Google API key in your local environment or Streamlit secrets.

## Run Locally

```bash
streamlit run app.py
```

## Future Improvements

- Support multiple PDF uploads
- Chat history management
- Downloadable answer summaries
- OCR support for scanned documents
- Improved source verification

## Author

Vaishnav Yewale

Computer Engineering Student.
Vaishnav Yewale

Computer Engineering Student
