# Chat with PDF — Production RAG Application

A scalable, production-ready **Retrieval-Augmented Generation (RAG)** application that lets you upload PDF documents and ask contextual questions about their content using semantic search and a local LLM.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI + Python 3.11+ |
| Frontend | Vanilla HTML / CSS / JS |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| Vector DB | Milvus (IVF_FLAT, Cosine similarity) |
| LLM | Ollama (`llama3.2:1b`) |
| PDF Parsing | PyMuPDF |

---

## Project Structure

```
chat-with-pdf/
├── app/
│   ├── main.py                  # FastAPI app factory + lifespan
│   ├── routes/
│   │   ├── upload.py            # POST /upload
│   │   ├── chat.py              # POST /chat
│   │   └── health.py            # GET /health
│   ├── services/
│   │   ├── pdf_service.py       # PDF text extraction
│   │   ├── embedding_service.py # Sentence embedding (cached singleton)
│   │   ├── retriever_service.py # Milvus semantic search
│   │   ├── llm_service.py       # Ollama inference
│   │   ├── memory_service.py    # Sliding-window conversation memory
│   │   └── rag_pipeline.py      # End-to-end RAG orchestration
│   ├── db/
│   │   └── milvus_client.py     # Connection + CRUD + search
│   ├── prompts/
│   │   └── prompt_template.py   # Grounded prompt templates
│   ├── utils/
│   │   ├── chunking.py          # Sliding-window text chunker
│   │   └── logger.py            # Structured logging
│   └── models/
│       ├── request_models.py    # Pydantic request schemas
│       └── response_models.py   # Pydantic response schemas
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── requirements.txt
├── .env.example
├── docker-compose.yml
└── README.md
```

---

## Prerequisites

- Python 3.11+
- Docker Desktop (for Milvus)
- [Ollama](https://ollama.com) installed locally

---

## Setup & Run

### Step 1 — Clone and navigate

```bash
cd chat-with-pdf
```

### Step 2 — Start Milvus via Docker

```bash
docker compose up -d
```

Wait ~30 seconds for Milvus to initialize. Verify:

```bash
docker compose ps
# All three services (etcd, minio, milvus) should show "healthy"
```

### Step 3 — Install and pull Ollama model

```bash
# Install Ollama from https://ollama.com then:
ollama serve          # Start Ollama server (keep running)
ollama pull llama3.2:1b
```

### Step 4 — Set up Python environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### Step 5 — Configure environment

```bash
cp .env.example .env
# Edit .env if your Milvus/Ollama ports differ
```

### Step 6 — Start the backend

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### Step 7 — Open the frontend

Navigate to: **http://localhost:8000**

The frontend is served directly by FastAPI as static files.

---

## API Reference

### `GET /health`

Returns system health status.

```bash
curl http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "services": {
    "milvus": { "status": "connected", "entities": 0 },
    "ollama": { "status": "reachable", "model_available": true },
    "embedding_model": { "status": "loaded", "dimension": 384 }
  },
  "version": "1.0.0"
}
```

---

### `POST /upload`

Upload and index a PDF document.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@your_document.pdf"
```

**Response:**
```json
{
  "success": true,
  "message": "PDF processed and indexed successfully. 42 chunks stored.",
  "filename": "your_document.pdf",
  "chunks": 42,
  "doc_id": "your_document_pdf"
}
```

---

### `POST /chat`

Ask a question about the uploaded document.

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What are the key findings?",
    "session_id": "user_session_001",
    "top_k": 5
  }'
```

**Response:**
```json
{
  "success": true,
  "answer": "The key findings include...",
  "session_id": "user_session_001",
  "sources": [
    "Chunk snippet 1...",
    "Chunk snippet 2..."
  ]
}
```

---

## Architecture Details

### RAG Pipeline (Chat Flow)

```
User Query
  → EmbeddingService.embed_query()
  → MilvusClient.search() [IVF_FLAT, Cosine]
  → RetrieverService (filter threshold 0.25)
  → build_rag_prompt() [grounded, no hallucination]
  → LLMService.generate() [Ollama llama3.2:1b, temp=0.1]
  → MemoryService.add_interaction() [sliding window, last 5 turns]
  → ChatResponse
```

### Upload Pipeline

```
PDF Upload
  → pdf_service.extract_text_from_pdf() [PyMuPDF]
  → chunking.chunk_text() [size=800, overlap=120]
  → EmbeddingService.embed_texts() [batch, normalized]
  → MilvusClient.insert_chunks() [IVF_FLAT indexed]
```

### Chunking

- **Chunk size:** 800 characters  
- **Overlap:** 120 characters  
- Sliding window ensures sentences split at boundaries are captured in adjacent chunks

### Memory

- Per-session sliding window (last 5 Q&A turns)
- Stored in-process Python dict (no Redis/DB dependency)
- For production scale: replace with Redis-backed store

### Prompt Grounding

The LLM is strictly instructed to:
- Answer **only** from retrieved document context
- Return `"Not available in document"` when context is insufficient
- Never hallucinate or use prior knowledge

---

## Configuration

All settings via `.env`:

| Variable | Default | Description |
|---|---|---|
| `MILVUS_HOST` | `localhost` | Milvus server hostname |
| `MILVUS_PORT` | `19530` | Milvus gRPC port |
| `MILVUS_COLLECTION` | `pdf_chunks` | Collection name |
| `OLLAMA_HOST` | `http://localhost:11434` | Ollama API URL |
| `OLLAMA_MODEL` | `llama3.2:1b` | LLM model name |
| `OLLAMA_TIMEOUT` | `120` | Inference timeout (seconds) |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Sentence transformer model |
| `EMBEDDING_DIM` | `384` | Embedding vector dimension |

---

## Stopping Services

```bash
# Stop Milvus
docker compose down

# Stop Ollama
# Ctrl+C in the terminal running `ollama serve`

# Deactivate venv
deactivate
```
