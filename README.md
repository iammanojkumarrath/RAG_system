# RAG Chatbot System 🤖

A **Retrieval-Augmented Generation (RAG)** system that combines document retrieval with local LLM inference to answer questions based on your own documents. The system runs entirely locally without requiring API keys or internet connectivity.

## Table of Contents
- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Project Structure](#project-structure)
- [How It Works](#how-it-works)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [Configuration](#configuration)
- [Troubleshooting](#troubleshooting)

---

## Overview

This RAG system enables you to:
- Upload and index documents automatically
- Ask questions about your documents
- Get accurate answers grounded in your data
- Run everything locally without cloud dependencies

The system uses:
- **TinyLlama 1.1B** - A lightweight local LLM for generating answers
- **FAISS** - Facebook AI Similarity Search for fast vector retrieval
- **Sentence Transformers** - For encoding documents and queries into embeddings
- **FastAPI** - For building a REST API and web interface

---

## Architecture

### System Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                         RAG SYSTEM ARCHITECTURE                     │
└─────────────────────────────────────────────────────────────────────┘

                           USER INTERFACE
                                │
                                ▼
                    ┌────────────────────────┐
                    │   Web Browser (React)  │
                    │   /index.html          │
                    └────────────────────────┘
                                │
                    HTTP Requests│Response
                                ▼
                    ┌────────────────────────┐
                    │     FastAPI Server     │
                    │     /main.py           │
                    └────────────────────────┘
                                │
                ┌───────────────┼───────────────┐
                ▼               ▼               ▼
         ┌──────────────┐ ┌──────────────┐ ┌──────────────┐
         │   /ask       │ │  /status     │ │  /upload     │
         │  Endpoint    │ │  Endpoint    │ │  Endpoint    │
         └──────────────┘ └──────────────┘ └──────────────┘
                │
                ▼
        ┌──────────────────────┐
        │  VectorDB Class      │
        │  ┌────────────────┐  │
        │  │ FAISS Index    │  │◄─── Vector Search
        │  │ (Vector Store) │  │
        │  └────────────────┘  │
        │  ┌────────────────┐  │
        │  │ Doc Mapping    │  │
        │  │ & Metadata     │  │
        │  └────────────────┘  │
        └──────────────────────┘
                │
        ┌───────┴────────┐
        ▼                ▼
    ┌─────────────┐  ┌──────────────────┐
    │ Query       │  │ Context Chunks   │
    │ Embedding   │  │ Retrieved from   │
    │             │  │ Document Index   │
    └─────────────┘  └──────────────────┘
        │ (SentenceTransformers)
        │
        ▼
    ┌──────────────────────────────────┐
    │  Question + Context              │
    │  ┌──────────────────────────────┐│
    │  │ LLM Generation               ││
    │  │ TinyLlama-1.1B               ││
    │  │ (engine.py)                  ││
    │  └──────────────────────────────┘│
    └──────────────────────────────────┘
        │
        ▼
    ┌──────────────────────────────────┐
    │  Answer                          │
    │  (Grounded in Document Data)     │
    └──────────────────────────────────┘
        │
        ▼
    [Response to User]

```

---

## Data Flow Diagram

```
                    DOCUMENT INGESTION FLOW
                    
    User Uploads File
            │
            ▼
    ┌──────────────────────────────────┐
    │ extract_text_from_file()         │
    │ - Read file content              │
    │ - Decode bytes to string         │
    └──────────────────────────────────┘
            │
            ▼
    ┌──────────────────────────────────┐
    │ add_document()                   │
    │ - Split into chunks (500 chars)  │
    │ - Overlap: 50 characters         │
    └──────────────────────────────────┘
            │
            ▼
    ┌──────────────────────────────────┐
    │ SentenceTransformer.encode()     │
    │ - Convert chunks to embeddings   │
    │ - 384-dimensional vectors        │
    └──────────────────────────────────┘
            │
            ▼
    ┌──────────────────────────────────┐
    │ FAISS Index                      │
    │ - Store vectors                  │
    │ - Build search index             │
    └──────────────────────────────────┘
            │
            ▼
    ┌──────────────────────────────────┐
    │ Doc Metadata Map                 │
    │ - Map ID to chunk text           │
    │ - Store document info            │
    └──────────────────────────────────┘


                    QUESTION ANSWERING FLOW

    User Asks Question
            │
            ▼
    ┌──────────────────────────────────┐
    │ embed_model.encode([query])      │
    │ - Convert query to embedding     │
    │ - 384-dimensional vector         │
    └──────────────────────────────────┘
            │
            ▼
    ┌──────────────────────────────────┐
    │ FAISS Index Search               │
    │ - Find k=3 nearest neighbors     │
    │ - Filter by distance < 1.5       │
    └──────────────────────────────────┘
            │
            ▼
    ┌──────────────────────────────────┐
    │ Retrieve Relevant Chunks         │
    │ - Get text from doc_map          │
    │ - Concatenate into context       │
    └──────────────────────────────────┘
            │
            ▼
    ┌──────────────────────────────────┐
    │ LLM Prompt Construction          │
    │ [System] + [Context] + [Query]   │
    └──────────────────────────────────┘
            │
            ▼
    ┌──────────────────────────────────┐
    │ TinyLlama Generation             │
    │ - max_tokens: 256                │
    │ - Grounded in context            │
    └──────────────────────────────────┘
            │
            ▼
    ┌──────────────────────────────────┐
    │ Return Answer to User            │
    │ + Context snippet                │
    │ + Status info                    │
    └──────────────────────────────────┘
```

---

## Features

✅ **Local Processing** - No cloud APIs, data stays on your machine  
✅ **Fast Retrieval** - FAISS for lightning-fast vector search  
✅ **Smart Chunking** - Documents split into overlapping chunks for better context  
✅ **Web Interface** - Modern, responsive UI for easy interaction  
✅ **REST API** - Programmatic access via HTTP endpoints  
✅ **Automatic Loading** - Documents in `/data` folder loaded on startup  
✅ **Multiple Formats** - Supports `.txt`, `.pdf`, `.doc`, `.docx` files  
✅ **Context Awareness** - Shows which document chunks were used for answers  
✅ **Status Monitoring** - Check system status and document index size  

---

## System Requirements

| Component | Requirement |
|-----------|-------------|
| **Python** | 3.8+ |
| **RAM** | 8GB minimum (16GB recommended) |
| **Disk Space** | 3GB (for models and dependencies) |
| **GPU** | Optional (CPU-only supported) |
| **OS** | Linux, macOS, Windows |

---

## Installation

### 1. Clone/Download Project

```bash
cd ~/Desktop/Project/RAG_system
```

### 2. Create Virtual Environment

```bash
python3 -m venv app/myenv
source app/myenv/bin/activate  # On Windows: app\myenv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install fastapi uvicorn faiss-cpu sentence-transformers llama-cpp-python numpy
```

### 4. Download Models

The TinyLlama model should be placed at: `models/tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf`

If not present, download it:
```bash
mkdir -p models
cd models
wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf
cd ..
```

### 5. Prepare Data

Place your documents in the `data/` folder:

```bash
data/
├── document1.txt
├── document2.pdf
└── document3.docx
```

---

## Project Structure

```
RAG_system/
│
├── app/
│   ├── main.py              # FastAPI server & VectorDB implementation
│   ├── engine.py            # LLM & Embedding model initialization
│   ├── index.html           # Web UI (React-based)
│   └── myenv/               # Virtual environment
│
├── models/
│   └── tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf  # Local LLM weights
│
├── data/
│   ├── ai_overview.txt      # Sample documents
│   └── [your documents]     # Add your files here
│
└── README.md                # This file
```

---

## How It Works

### 1. **Document Indexing**

When the system starts, it:
- Reads all documents from the `data/` folder
- Splits each document into overlapping chunks (500 chars with 50 char overlap)
- Converts chunks to 384-dimensional embeddings using `all-MiniLM-L6-v2`
- Stores embeddings in FAISS index with metadata mapping

**Why overlapping chunks?** Ensures important information isn't lost at chunk boundaries.

### 2. **Query Processing**

When you ask a question:
- Your query is embedded using the same embedding model
- FAISS searches for the 3 most similar chunks (by L2 distance)
- Distance threshold < 1.5 filters out irrelevant chunks
- Retrieved chunks are combined into context

### 3. **Answer Generation**

With the context and query:
- LLM receives system prompt instructing it to answer only from context
- TinyLlama generates a response up to 256 tokens
- Answer is grounded in your documents (no hallucination)

---

## Usage

### Start the Server

```bash
cd app
source myenv/bin/activate
python main.py
```

Server runs at: `http://localhost:8000`

### Web Interface

1. Open `http://localhost:8000` in your browser
2. Type your question
3. Click "Ask"
4. Get an answer grounded in your documents

### Using the API

#### Ask a Question

```bash
curl "http://localhost:8000/ask?q=What%20is%20AI?"
```

Response:
```json
{
  "status": "success",
  "answer": "AI is Artificial Intelligence...",
  "context_used": "AI refers to machine learning systems..."
}
```

#### Check Status

```bash
curl "http://localhost:8000/status"
```

Response:
```json
{
  "documents_loaded": 3,
  "total_chunks": 245,
  "ready": true
}
```

---

## API Endpoints

| Method | Endpoint | Description | Parameters |
|--------|----------|-------------|------------|
| GET | `/` | Serve web UI | - |
| GET | `/ask` | Answer question | `q` (query string) |
| GET | `/status` | System status | - |

### Response Format

All endpoints return JSON:
```json
{
  "status": "success|error",
  "answer": "The answer or error message",
  "context_used": "Optional context snippet"
}
```

---

## Configuration

### Model Parameters (in `engine.py`)

```python
# Context window size (max tokens to consider)
llm = Llama(model_path=model_path, n_ctx=2048)

# Generation parameters
response = llm(prompt, max_tokens=256, stop=["<|user|>"])
```

### Chunking Parameters (in `main.py`)

```python
chunk_size = 500        # Characters per chunk
chunk_overlap = 50      # Character overlap between chunks
```

### Search Parameters (in `main.py`)

```python
k = 3                   # Number of chunks to retrieve
distance_threshold = 1.5  # L2 distance filter
```

---

## Troubleshooting

### ❌ "Model file not found"

**Solution:** Download the TinyLlama model:
```bash
mkdir -p models
cd models
wget https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf
```

### ❌ "No documents loaded"

**Solution:** Ensure documents are in `data/` folder with correct extensions (.txt, .pdf, .doc, .docx)

### ❌ "Out of memory error"

**Solution:** 
- Reduce `chunk_size` in main.py
- Reduce `n_ctx` in engine.py
- Use a machine with more RAM

### ❌ "Answer is not grounded in context"

**Solution:** The distance threshold might be too high. Adjust in `main.py`:
```python
if distance < 1.2:  # Lower = stricter relevance
```

### ❌ Server crashes on startup

**Solution:** Check models folder, ensure FAISS is correctly installed:
```bash
pip install --force-reinstall faiss-cpu
```

---

## Performance Metrics

| Metric | Value |
|--------|-------|
| **Embedding Time (per chunk)** | ~5ms |
| **Vector Search Time** | ~10ms |
| **LLM Response Generation** | 1-5 seconds |
| **Total Response Time** | 2-6 seconds |
| **Max Concurrent Questions** | Limited by CPU/RAM |

---

## Dependencies Overview

| Package | Version | Purpose |
|---------|---------|---------|
| **FastAPI** | 0.128.0+ | REST API framework |
| **Uvicorn** | - | ASGI server |
| **FAISS** | 1.13.2+ | Vector similarity search |
| **Sentence-Transformers** | - | Embedding generation |
| **llama-cpp-python** | 0.3.16+ | LLM inference |
| **NumPy** | 2.4.1+ | Numerical computing |

---

## Future Enhancements

- 🔄 Support for more LLMs (Mistral, Llama2, etc.)
- 💾 Persistent database storage
- 🔐 Authentication & multi-user support
- 📊 Query analytics and logging
- ⚡ GPU acceleration support
- 🌐 Multi-language support
- 📝 Document update/deletion endpoints

---

## License

This project is open source. Modify and use freely for your needs.

---

## Author

Created by: Manoj Kumar Rath

---

## Support

For issues or questions, ensure you have:
- ✅ Correct Python version (3.8+)
- ✅ Virtual environment activated
- ✅ All dependencies installed
- ✅ Model files downloaded
- ✅ Documents in data folder

Start the server with debug mode for more information:
```bash
python -u main.py
```
# RAG_system
