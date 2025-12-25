# RAG Chatbot - Complete Architecture Overview

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                          │
│                    (React-based Web Frontend)                   │
│                    http://localhost:8000/app                    │
└────────────────────────────┬────────────────────────────────────┘
                              │ HTTP POST /query
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                      FASTAPI BACKEND                            │
│                         (app/api.py)                            │
│  • REST API Endpoint: /query                                    │
│  • Request Validation                                           │
│  • Response Formatting                                          │
└────────────────────────────┬────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                    RAG SERVICE LAYER                            │
│                        (app/rag.py)                             │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Question Classification                                 │   │
│  │  • Counting Questions                                    │   │
│  │  • Enumeration Questions                                 │   │
│  │  • Aggregation Questions (max/min/avg)                   │   │
│  │  • Combined Questions (types + counts)                   │   │
│  └──────────────────────────────────────────────────────────┘   │
│                             │                                   │
│                             ▼                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  SmartRetriever                                          │   │
│  │  • Regular: 12 documents                                 │   │
│  │  • Counting: 500-1000 documents                          │   │
│  │  • Aggregation: ALL documents (up to 10K)                │   │
│  │  • Location filtering                                    │   │
│  └──────────────────────────────────────────────────────────┘   │
│                             │                                   │
│                             ▼                                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │  Processing Strategy                                     │   │
│  │  • MapReduce (for large datasets)                        │   │
│  │  • Programmatic Extraction (for aggregations)            │   │
│  │  • LLM-based (for complex queries)                       │   │
│  └──────────────────────────────────────────────────────────┘   │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    VECTOR STORE (FAISS)                         │
│              storage/faiss_index/                               │
│  • Semantic Search                                              │
│  • Similarity Retrieval                                         │
│  • Metadata Filtering                                           │
└────────────────────────────┬────────────────────────────────────┘
                             │
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    LLM (GROQ API)                               │
│              llama-3.1-8b-instant                               │
│  • Answer Generation                                            │
│  • Context Synthesis                                            │
└─────────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
RAG CHATBOT/
├── app/
│   ├── __init__.py          # Package initialization
│   ├── api.py               # FastAPI REST API endpoints
│   ├── config.py            # Configuration management (Pydantic Settings)
│   ├── ingest.py             # Data ingestion pipeline
│   └── rag.py               # Core RAG logic (900+ lines)
│
├── data/
│   ├── pdfs/                # PDF documents storage
│   └── tabular/             # CSV/Excel files storage
│
├── storage/
│   └── faiss_index/         # Persistent FAISS vector store
│       ├── index.faiss      # Vector embeddings
│       └── index.pkl        # Metadata
│
├── web/
│   └── index.html           # React-based frontend UI
│
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
└── .env                      # Environment variables (API keys)
```

## 🔄 Data Flow & Processing Pipeline

### Phase 1: Data Ingestion (`python -m app.ingest`)

```
PDF Files (data/pdfs/)
    │
    ├─→ PyPDFLoader (primary)
    │   └─→ Fallback: PyMuPDFLoader
    │
    └─→ Text Extraction → Document Objects

CSV/Excel Files (data/tabular/)
    │
    ├─→ pandas.read_csv() / read_excel()
    │
    └─→ Row-by-row conversion
        └─→ Format: "col1: val1; col2: val2; ..."
        └─→ Rich metadata (column values stored)
```

**Chunking:**
- RecursiveCharacterTextSplitter
- Chunk size: 800 characters
- Overlap: 100 characters
- Preserves context across chunks

**Embedding:**
- Model: `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace)
- Local model (no API cost)
- 384-dimensional vectors

**Indexing:**
- FAISS (Facebook AI Similarity Search)
- Persisted to disk: `storage/faiss_index/`
- Fast similarity search at query time

### Phase 2: Query Processing (Runtime)

```
User Question
    │
    ├─→ Question Classification
    │   ├─→ Counting? (how many, count, total)
    │   ├─→ Enumeration? (what are, list, types)
    │   ├─→ Aggregation? (max, min, highest, lowest)
    │   └─→ Combined? (types + counts)
    │
    ├─→ Smart Retrieval
    │   ├─→ Regular: k=12 documents
    │   ├─→ Counting: k=500-1000 documents
    │   ├─→ Aggregation: k=10,000 (all documents)
    │   └─→ Location filtering (if applicable)
    │
    ├─→ Processing Strategy
    │   ├─→ MapReduce (for large document sets)
    │   │   ├─→ Batch processing (12 docs/batch)
    │   │   ├─→ Extract info per batch
    │   │   └─→ Combine results
    │   │
    │   ├─→ Programmatic Extraction
    │   │   ├─→ Type extraction (regex + metadata)
    │   │   ├─→ Counting (direct matching)
    │   │   └─→ Aggregation (max/min/avg calculation)
    │   │
    │   └─→ LLM Processing
    │       └─→ Context + Question → Answer
    │
    └─→ Response Formatting
        └─→ Conversational answer + Sources (optional)
```

## 🧩 Core Components

### 1. **API Layer** (`app/api.py`)
- **FastAPI** REST API
- Endpoint: `POST /query`
- Request: `{question: str, include_sources: bool}`
- Response: `{answer: str, sources: list[str]}`
- Static file serving for frontend (`/app`)

### 2. **Configuration** (`app/config.py`)
- **Pydantic Settings** for type-safe config
- Environment variable support (`.env` file)
- Configurable parameters:
  - Groq API key & model
  - Chunk size & overlap
  - Top-k retrieval count
  - Data directories

### 3. **Ingestion Pipeline** (`app/ingest.py`)
- Loads PDFs and tabular data
- Chunks documents
- Generates embeddings
- Builds FAISS index
- One-time or refresh operation

### 4. **RAG Engine** (`app/rag.py`) - **Core Component**

#### Key Classes & Functions:

**`load_pdf_documents()`**
- Loads PDFs with PyPDF/PyMuPDF fallback
- Returns LangChain Document objects

**`load_tabular_documents()`**
- Converts CSV/Excel rows to Documents
- Stores column values in metadata for filtering
- Format: `"col1: val1; col2: val2; ..."`

**`SmartRetriever`**
- Intelligent document retrieval
- Adapts `k` based on question type
- Post-filters by location/status
- Handles token limits

**`RAGService`**
- Main orchestration class
- Question classification
- Chain building (MapReduce vs Standard)
- Answer generation

**Processing Methods:**
- `_extract_types_and_counts()` - Programmatic type extraction
- `_count_matching_items()` - Direct counting
- `_extract_numeric_values()` - Max/min/avg extraction
- `_process_with_mapreduce()` - Batch processing
- `_combine_batch_results()` - Result aggregation

### 5. **Frontend** (`web/index.html`)
- **React 18** (via CDN)
- **Tailwind CSS** for styling
- Chat interface with:
  - Message bubbles
  - Source citations
  - Loading states
  - Error handling

## 🎯 Key Features & Capabilities

### 1. **Multi-Format Data Support**
- ✅ PDF documents (PyPDF + PyMuPDF)
- ✅ CSV files (pandas)
- ✅ Excel files (.xlsx, .xls)

### 2. **Intelligent Question Handling**

**Counting Questions:**
- "How many properties are sold?"
- Retrieves 500-1000 documents
- Programmatic counting for accuracy
- Handles location filters

**Enumeration Questions:**
- "What are the different property types?"
- Retrieves 300+ documents
- Extracts all distinct values
- No duplicates

**Aggregation Questions:**
- "What is the highest price?"
- Retrieves ALL documents (up to 10K)
- Programmatic max/min/avg extraction
- Accurate results

**Combined Questions:**
- "What are the property types in Bangalore and their counts?"
- Extracts types + counts programmatically
- Single comprehensive answer

### 3. **Smart Retrieval Strategies**

| Question Type | Documents Retrieved | Processing Method |
|--------------|-------------------|------------------|
| Regular | 12 | Standard LLM |
| Counting | 500-1000 | MapReduce + Programmatic |
| Enumeration | 300+ | MapReduce |
| Aggregation | 10,000 (all) | Programmatic Extraction |
| Combined | 500-1000 | Programmatic Extraction |

### 4. **Token Limit Management**
- **Problem**: Groq free tier has 6000 token limit
- **Solution**: MapReduce pattern
  - Splits large document sets into batches
  - Processes each batch separately
  - Combines results intelligently
- **Result**: Can handle 10,000+ documents without token overflow

### 5. **Location & Filter Support**
- Detects location mentions (Bangalore, Mumbai, etc.)
- Filters documents by location
- Handles variations (Bangalore/Bengaluru)
- Works with metadata and content

## 🔧 Technologies Used

### Backend
- **Python 3.10+**
- **FastAPI** - Web framework
- **LangChain** - RAG orchestration
- **FAISS** - Vector similarity search
- **Groq API** - LLM (llama-3.1-8b-instant)
- **HuggingFace** - Embeddings (sentence-transformers)
- **Pydantic** - Configuration & validation
- **pandas** - Tabular data processing
- **PyPDF/PyMuPDF** - PDF parsing

### Frontend
- **React 18** - UI framework
- **Tailwind CSS** - Styling
- **Babel** - JSX transpilation (browser-based)

### Storage
- **FAISS** - Vector database (on-disk)
- **File System** - Document storage

## 📊 Performance Optimizations

1. **Lazy Loading**: Vector store loaded only on first query
2. **Batch Processing**: MapReduce for large document sets
3. **Programmatic Extraction**: Direct counting/aggregation (faster than LLM)
4. **Smart Retrieval**: Retrieves only what's needed
5. **Metadata Filtering**: Fast pre-filtering before LLM processing
6. **Token Management**: Batch processing prevents overflow

## 🚀 How It Works (End-to-End Example)

### Example Query: "How many properties are sold in Bangalore?"

1. **User sends query** → Frontend → FastAPI `/query` endpoint

2. **Question Classification**:
   - Detects: Counting question + Location filter
   - Sets: `is_counting=True`, location="Bangalore"

3. **Smart Retrieval**:
   - Retrieves 500-1000 documents (counting question)
   - Post-filters for "Bangalore" location
   - Gets ~176 matching documents

4. **Processing**:
   - Uses MapReduce pattern
   - Splits into batches of 12
   - Each batch: Programmatically counts "sold" status
   - Combines: Adds all batch counts

5. **Answer Generation**:
   - Format: "Based on analyzing all records in Bangalore, there are 176 sold properties."
   - Returns to user

### Example Query: "What are the property types in Bangalore and their counts?"

1. **Question Classification**:
   - Detects: Combined question (enumeration + counting)
   - Sets: `is_combined=True`

2. **Smart Retrieval**:
   - Retrieves 500-1000 documents
   - Filters for Bangalore

3. **Programmatic Extraction**:
   - Extracts property type from each document
   - Counts occurrences of each type
   - Result: `{"Villa": 45, "Apartment": 52, "Independent House": 38, ...}`

4. **Answer Formatting**:
   ```
   Based on analyzing all records in Bangalore, there are 5 different 
   property types with a total of 176 properties:
   
   - Apartment: 52
   - Villa: 45
   - Independent House: 38
   - Plot: 28
   - Commercial: 13
   ```

## 💡 Key Design Decisions

1. **Why FAISS?**
   - Fast similarity search
   - Handles large datasets efficiently
   - Local storage (no external DB needed)

2. **Why MapReduce?**
   - Handles token limits
   - Processes large document sets
   - Maintains accuracy

3. **Why Programmatic Extraction?**
   - More accurate than LLM for counting/aggregation
   - Faster processing
   - Lower API costs

4. **Why Groq?**
   - Fast inference (low latency)
   - Cost-effective
   - Good performance

5. **Why Local Embeddings?**
   - No API costs for embeddings
   - Faster processing
   - Works offline

## 🎓 Interview Talking Points

### Strengths:
- ✅ Handles multiple data formats (PDF, CSV, Excel)
- ✅ Intelligent question classification
- ✅ Scalable (handles 10K+ documents)
- ✅ Token-efficient (MapReduce pattern)
- ✅ Accurate (programmatic extraction for counts/aggregations)
- ✅ Production-ready (error handling, logging, validation)

### Challenges Solved:
- ✅ Token limit management
- ✅ Accurate counting for large datasets
- ✅ Complete enumeration (no missing types)
- ✅ Location-based filtering
- ✅ Combined question handling

### Future Enhancements:
- Conversation memory/context
- Multi-user support
- Caching for common queries
- Database backend for metadata
- Advanced filtering UI

## 📈 Scalability

- **Current**: Handles 10,000+ documents
- **Vector Search**: O(log n) complexity (FAISS)
- **Batch Processing**: Processes in chunks (memory-efficient)
- **Horizontal Scaling**: Can add more API instances
- **Storage**: FAISS index can be shared across instances

---

**Total Lines of Code**: ~1,100 lines
**Architecture**: Modular, extensible, production-ready

