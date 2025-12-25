# RAG Chatbot - Interview Quick Reference

## 🎯 Elevator Pitch (30 seconds)

"I built a production-ready RAG chatbot that answers questions over PDFs, CSVs, and Excel files. It uses LangChain + FAISS for vector search, Groq for LLM inference, and includes intelligent question classification that adapts retrieval strategies. The system handles counting, enumeration, and aggregation questions accurately, even with 10,000+ documents, using MapReduce to stay within token limits."

## 🏗️ Architecture in 3 Layers

### Layer 1: Data Ingestion
- **Input**: PDFs, CSV, Excel files
- **Process**: Extract → Chunk → Embed → Index
- **Output**: FAISS vector store (persistent)

### Layer 2: Query Processing
- **Input**: User question
- **Process**: Classify → Retrieve → Process → Generate
- **Output**: Answer + Sources

### Layer 3: API & Frontend
- **Backend**: FastAPI REST API
- **Frontend**: React-based chat UI
- **Communication**: HTTP/JSON

## 🔑 Key Components

| Component | Purpose | Technology |
|-----------|---------|------------|
| **Ingestion** | Process documents into vectors | LangChain, FAISS, HuggingFace |
| **Retrieval** | Find relevant documents | FAISS (semantic search) |
| **Processing** | Extract/aggregate information | MapReduce, Programmatic extraction |
| **Generation** | Create natural language answers | Groq API (LLM) |
| **API** | Expose functionality | FastAPI |
| **Frontend** | User interface | React + Tailwind CSS |

## 💡 Smart Features

1. **Question Classification**
   - Automatically detects: Counting, Enumeration, Aggregation, Combined
   - Adapts retrieval strategy accordingly

2. **Adaptive Retrieval**
   - Regular: 12 docs
   - Counting: 500-1000 docs
   - Aggregation: ALL docs (up to 10K)

3. **Token Management**
   - MapReduce pattern for large document sets
   - Batch processing (12 docs/batch)
   - Stays within 6000 token limit

4. **Programmatic Extraction**
   - Direct counting (no LLM guessing)
   - Type extraction with regex + metadata
   - Max/min/avg calculations

## 📊 Data Flow Example

**Question**: "How many properties are sold in Bangalore?"

```
1. Classify → Counting + Location filter
2. Retrieve → 500-1000 documents, filter for Bangalore
3. Process → MapReduce: Count "sold" in batches
4. Combine → Add all batch counts
5. Answer → "176 sold properties in Bangalore"
```

## 🎓 Technical Highlights

### Problem-Solving:
- **Token Limits**: MapReduce batch processing
- **Accuracy**: Programmatic extraction for counts
- **Scalability**: Handles 10K+ documents
- **Multi-format**: PDF, CSV, Excel support

### Technologies:
- **LangChain**: RAG orchestration
- **FAISS**: Vector similarity search
- **Groq**: Fast LLM inference
- **FastAPI**: Modern Python web framework
- **React**: Interactive frontend

### Code Quality:
- Modular architecture
- Type hints (Python typing)
- Error handling & logging
- Configuration management (Pydantic)
- Production-ready

## 🚀 Demo Flow

1. **Setup**: `python -m app.ingest` (builds vector index)
2. **Start**: `uvicorn app.api:app --reload`
3. **Access**: `http://localhost:8000/app`
4. **Query**: "What are the property types in Bangalore and their counts?"
5. **Result**: Complete breakdown with accurate counts

## 📈 Metrics & Performance

- **Documents Supported**: 10,000+
- **Query Types**: 4 (counting, enumeration, aggregation, combined)
- **Retrieval Speed**: <100ms (FAISS)
- **Answer Generation**: 2-5 seconds (depends on complexity)
- **Token Efficiency**: Batch processing prevents overflow
- **Accuracy**: Programmatic extraction ensures correctness

## 🎯 Key Achievements

✅ Built end-to-end RAG pipeline
✅ Handles multiple data formats
✅ Intelligent question classification
✅ Scalable to large datasets
✅ Token-efficient processing
✅ Production-ready architecture
✅ Modern, interactive UI

---

**Quick Stats:**
- **Total Code**: ~1,100 lines
- **Components**: 5 main modules
- **Technologies**: 10+ libraries
- **Features**: 4 question types, 3 data formats

