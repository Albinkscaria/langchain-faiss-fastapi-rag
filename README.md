## Simple LangChain + FAISS RAG Service

This project is a minimal Retrieval-Augmented Generation (RAG) pipeline that
processes PDFs, stores embeddings in FAISS, and exposes a FastAPI endpoint for
answering questions with an LLM (Groq models by default).

### 1. Prerequisites

- Python 3.10+
- A Groq API key (sign up at groq.com)

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

### 2. Environment Variables

Create a `.env` file or export the variables manually:

```
GROQ_API_KEY=your_groq_api_key_here
RAG_MODEL=llama-3.1-8b-instant
```

All configuration options and defaults live in `app/config.py`.

### 3. Add PDFs / CSV / Excel

- Place any PDFs you want to make searchable under `data/pdfs/`. They will be
  parsed via PyPDF first and fall back to PyMuPDF for problematic files.
- Place any CSV or Excel files under `data/tabular/`. Each row is converted into
  a text description (e.g. `column1: value1; column2: value2; ...`) and indexed.

### 4. Build / Refresh the Vector Store

```bash
python -m app.ingest
```

This extracts text, chunks it, embeds chunks with a local Hugging Face
`sentence-transformers` model (no API cost), and writes a FAISS index to
`storage/faiss_index/`. Groq is only used at query time for answer generation.

**Smart Retrieval**: The system automatically detects counting questions (e.g., "how many
are sold?") and retrieves many more documents (200-500) to ensure accurate counts.
For regular questions, it uses efficient semantic search (default: 12 documents).

### 5. Run the FastAPI Service

```bash
uvicorn app.api:app --reload --port 8000
```

Send questions to the `/query` endpoint:

```bash
curl -X POST http://localhost:8000/query -H "Content-Type: application/json" ^
     -d "{\"question\":\"What does the PDF say about refunds?\"}"
```

### 6. Project Structure

```
d:\RAG CHATBOT
├── app
│   ├── __init__.py
│   ├── api.py          # FastAPI service + endpoints
│   ├── config.py       # Centralised settings
│   ├── ingest.py       # CLI to build the FAISS store
│   └── rag.py          # RAG pipeline helpers
├── data/pdfs           # Drop PDFs here
├── requirements.txt
└── storage             # Persisted FAISS index
```

Adjust `app/rag.py` if you want to switch to another embedding or chat model.

