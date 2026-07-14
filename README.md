# Enterprise RAG Chatbot

An intelligent, production-ready, and highly modular Retrieval-Augmented Generation (RAG) chatbot backend and frontend suite. It enables context-aware conversation using custom ingested documents (PDF, DOCX, CSV, TXT, MD) coupled with semantic vector search (ChromaDB) and state-of-the-art LLMs (OpenAI GPT, Google Gemini, local Ollama models).

---

## 🏗️ Architecture Overview

The system consists of two decoupled services orchestrating ingestion, embedding, vector databases, query rephrasing, and LLM text generation:

```mermaid
graph TD
    User([User Client]) <-->|HTTPS / SSE Stream| Streamlit[Streamlit UI]
    Streamlit <-->|HTTP REST / JSON| FastAPI[FastAPI Backend]
    
    subgraph Ingestion Pipeline
        FastAPI -->|1. Raw File Ingestion| DocLoader[Document Loader]
        DocLoader -->|2. Clean & Split text| CharacterSplitter[Recursive Character Splitter]
        CharacterSplitter -->|3. Generate Embeddings| Embeddings[Embeddings Model]
        Embeddings -->|4. Index Vectors| ChromaDB[(ChromaDB Vector Store)]
    end
    
    subgraph Query & Retrieval Pipeline
        FastAPI -->|5. Rephrase follow-up query| RephraseLLM[LLM Rephraser]
        RephraseLLM -->|6. Retrieve context chunks| Retriever[Hybrid / Semantic Retriever]
        ChromaDB -->|7. Fetched context chunks| Retriever
        Retriever -->|8. Cosine Similarity Filter| ContextCompressor[Context Compressor]
        ContextCompressor -->|9. Injected QA Prompt| QALLM[LLM Q&A Engine]
        QALLM -->|10. Stream tokens / citations / confidence| User
    end
```

---

## 🛠️ Tech Stack

- **Python 3.12+**
- **Web Services**: FastAPI, Uvicorn, Streamlit
- **RAG & GenAI Framework**: LangChain
- **Vector Database**: ChromaDB
- **Embedding Providers**: OpenAI Embeddings, HuggingFace (`sentence-transformers`), Ollama Embeddings
- **LLM Engines**: OpenAI GPT-4o, Google Gemini, Ollama Llama 3 / Mistral
- **Document Parsers**: PyPDF, python-docx, CSV DictReader
- **Deployment**: Docker & Docker-Compose

---

## 🚀 Getting Started

### Local Development Setup

#### Prerequisites
- Python 3.12+ (Python 3.14 compatible)
- Pip / Virtualenv

#### 1. Clone the Repository
Clone this repository to your local workspace directory.

#### 2. Configure Environment Variables
Create a `.env` file in the root directory by copying the template:
```bash
cp .env.example .env
```
Open `.env` and fill in your details (e.g. `OPENAI_API_KEY`, custom ports, or model toggles).

#### 3. Setup Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# On Windows PowerShell:
.\.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

#### 4. Run the Backend API Server
```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
The FastAPI API documentation will be available at [http://127.0.0.1:8000/api/v1/docs](http://127.0.0.1:8000/api/v1/docs).

#### 5. Run the Streamlit UI Client
In a new terminal window (with virtual environment active):
```bash
streamlit run frontend/app.py --server.port 8501
```
Open your browser at [http://localhost:8501](http://localhost:8501) to interact with the chatbot.

---

### Run with Docker Compose

Running with Docker Compose sets up the backend (port 8000) and frontend (port 8501) automatically, with volume mounts configured for database persistence.

```bash
# Build and run containers
docker-compose up --build
```
To stop the services, run:
```bash
docker-compose down
```

---

## 🔌 API Endpoints Documentation

All endpoints require the security token provided in the `X-API-Key` header (except `/health`).

### Health Check
- **Endpoint**: `GET /api/v1/health`
- **Description**: Returns server running status.
- **Header**: None

### Ingest/Upload Document
- **Endpoint**: `POST /api/v1/documents/upload`
- **Description**: Ingests, cleans, splits, and indexes files to ChromaDB.
- **Payload**: Multipart File upload (`file`). Supports `.pdf`, `.docx`, `.csv`, `.txt`, `.md`.

### List Documents
- **Endpoint**: `GET /api/v1/documents`
- **Description**: Returns list of all indexed source filenames.

### Delete Document
- **Endpoint**: `DELETE /api/v1/documents/{filename}`
- **Description**: Deletes the source file from disk and deletes all associated vectors from ChromaDB.

### RAG Chat / Interact
- **Endpoint**: `POST /api/v1/chat`
- **Description**: Handles follow-up query rephrasing, semantic context lookup, and response generation.
- **Payload** (`application/json`):
```json
{
  "question": "What is the security protocol?",
  "chat_history": [
    {"role": "user", "content": "Hello!"},
    {"role": "assistant", "content": "Hello, how can I assist you today?"}
  ],
  "filter_filename": "security_doc.pdf",
  "use_compression": false,
  "use_hybrid": true,
  "top_k": 5,
  "stream": true
}
```
- **Returns**: Returns Server-Sent Events (SSE) data stream of token objects if `stream: true`, or a standard JSON response (`ChatResponse`) if `stream: false`.

---

## 📊 RAG Evaluation

We use **RAGAS** to run automated evaluation of the retrieval and response pipelines.

1. Ensure a valid `OPENAI_API_KEY` is present in your environment variables.
2. Run the evaluation script:
```bash
python scripts/evaluate_rag.py
```
This evaluates the pipeline against four core metrics:
- **Faithfulness**: Are facts grounded in context?
- **Answer Relevance**: Does the generated answer address the question?
- **Context Precision**: Are the retrieved documents relevant to the question?
- **Context Recall**: Does the context contain all facts in the ground truth?

---

## 🔬 Testing Suite

Execute standard unit and integration tests using pytest:
```bash
pytest tests/
```

---

## 🚢 Deployment Guide

### Render / Railway
1. **Repository**: Link your repository to the service.
2. **FastAPI Web Service**:
   - Set build command to `pip install -r requirements.txt`.
   - Set start command to `uvicorn app.main:app --host 0.0.0.0 --port $PORT`.
   - Add environment variables: `SECRET_API_KEY`, `OPENAI_API_KEY`, etc.
3. **Streamlit Web Service**:
   - Set start command to `streamlit run frontend/app.py --server.port $PORT --server.address 0.0.0.0`.
   - Set environmental variable: `BACKEND_URL` to point to the URL of the running FastAPI service.

### AWS (Elastic Beanstalk / ECS)
- Deploy using the multi-container Docker config or single service task definition.
- Mount an EFS volume under `/workspace/data` to ensure ChromaDB database persistence across restarts and autoscaling events.

### Azure (Container Apps)
- Build the Docker images and push them to Azure Container Registry (ACR).
- Launch a Container App environment containing both API and frontend containers.
- Mount Azure Files share to `/workspace/data` for persistent database storage.

---

## 🔧 Troubleshooting

#### 1. ChromaDB SQLite3 Error
Chroma requires SQLite 3.35.0+. If your system has an older SQLite version, install `pysqlite3-binary` and override standard sqlite3 behavior:
```python
__import__('pysqlite3')
import sys
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
```
*Note: This is automatically handled inside our ChromaStore wrapper if incompatibility is detected.*

#### 2. Model API Key Unauthorized
Verify that the `OPENAI_API_KEY` or `GOOGLE_API_KEY` in your `.env` contains the correct values without spaces or quotation marks.
