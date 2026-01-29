from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
# engine is imported lazily inside functions to avoid heavy imports at module import time
import faiss
import numpy as np
from pathlib import Path

app = FastAPI()

# Enable CORS for cross-origin requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files and homepage
@app.get("/")
async def read_root():
    # Prefer project-root `index.html` so the UI is served correctly
    project_index = Path(__file__).parent.parent / "index.html"
    if project_index.exists():
        return FileResponse(str(project_index), media_type="text/html")

    # Fallback to `app/index.html` if present
    app_index = Path(__file__).parent / "index.html"
    if app_index.exists():
        return FileResponse(str(app_index), media_type="text/html")

    return JSONResponse({"status": "error", "message": "index.html not found"}, status_code=404)

# Global vector store and document map
class VectorDB:
    def __init__(self, dimension=384):
        self.index = faiss.IndexFlatL2(dimension)
        self.doc_map = {}  # Maps vector IDs to text chunks
        self.doc_metadata = {}  # Stores metadata about documents
        self.vector_count = 0
    
    def add_document(self, text: str, doc_name: str):
        """Add document to vector DB with chunking and embeddings"""
        chunk_size = 500
        chunk_overlap = 50
        
        # Create chunks
        chunks = []
        for i in range(0, len(text), chunk_size - chunk_overlap):
            chunk = text[i:i+chunk_size]
            if len(chunk) > 50:
                chunks.append(chunk)
        
        if not chunks:
            return False
        
        # Lazy import embedder to avoid heavy startup memory usage
        from app.engine import get_embed_model
        embeddings = get_embed_model().encode(chunks)
        embeddings = np.array(embeddings).astype('float32')
        
        start_id = self.vector_count
        self.index.add(embeddings)
        
        for i, chunk in enumerate(chunks):
            idx = start_id + i
            self.doc_map[idx] = chunk
            self.doc_metadata[idx] = {"doc": doc_name, "chunk": i}
        
        self.vector_count += len(chunks)
        return True
    
    def search(self, query: str, k=3):
        """Search for relevant document chunks"""
        if self.vector_count == 0:
            return "", "No documents uploaded yet"
        
        from app.engine import get_embed_model
        query_vec = get_embed_model().encode([query])
        query_vec = np.array(query_vec).astype('float32')
        
        k = min(k, self.vector_count)
        D, I = self.index.search(query_vec, k=k)
        
        # Filter by L2 distance threshold (lower = more similar)
        relevant_chunks = [
            self.doc_map[idx] 
            for idx, distance in zip(I[0], D[0])
            if distance < 1.5 and idx in self.doc_map
        ]
        
        context = " ".join(relevant_chunks) if relevant_chunks else ""
        return context, None

# Initialize vector database
vector_db = VectorDB(dimension=384)

def extract_text_from_file(content: bytes, filename: str) -> str:
    """Extract text from uploaded file"""
    try:
        # Try UTF-8 first
        return content.decode('utf-8')
    except Exception:
        try:
            return content.decode('latin-1')
        except Exception:
            # Try PDF extraction
            try:
                import PyPDF2
                from io import BytesIO
                pdf_reader = PyPDF2.PdfReader(BytesIO(content))
                text = ""
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                return text
            except Exception:
                return ""

# Load documents from data folder on startup
def load_data_folder():
    """Load all documents from the data folder on startup"""
    data_folder = Path(__file__).parent.parent / "data"
    
    if data_folder.exists():
        print(f"Loading documents from {data_folder}...")
        for file_path in sorted(data_folder.glob("*")):
            if file_path.is_file() and file_path.suffix.lower() in ['.txt', '.pdf', '.doc', '.docx']:
                try:
                    with open(file_path, 'rb') as f:
                        content = f.read()
                    
                    text = extract_text_from_file(content, file_path.name)
                    success = vector_db.add_document(text, file_path.name)
                    
                    if success:
                        print(f"✓ Loaded: {file_path.name} ({vector_db.vector_count} total chunks)")
                    else:
                        print(f"✗ Failed to load: {file_path.name}")
                except Exception as e:
                    print(f"✗ Error loading {file_path.name}: {str(e)}")
        
        print(f"\nTotal documents loaded: {len(set(meta['doc'] for meta in vector_db.doc_metadata.values()))}")
        print(f"Total chunks in database: {vector_db.vector_count}\n")

# Load data on app startup (after FastAPI initializes)
@app.on_event("startup")
async def startup_event():
    """Kick off document loading in a background thread so the server can start immediately."""
    try:
        import threading

        def _load():
            try:
                load_data_folder()
            except Exception as e:
                print(f"Error loading data folder in background: {e}")

        threading.Thread(target=_load, daemon=True).start()
        print("Document loading started in background.")
    except Exception as e:
        print(f"Failed to start background loader: {e}")


@app.get("/reload")
async def reload_data():
    """Trigger reloading of the data folder (runs in background)."""
    try:
        import threading

        def _load_once():
            try:
                load_data_folder()
            except Exception as e:
                print(f"Error loading data folder (manual): {e}")

        threading.Thread(target=_load_once, daemon=True).start()
        return JSONResponse({"status": "started", "message": "Reload started in background"})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)})

@app.get("/ask")
async def ask_question(q: str):
    """Answer questions based on uploaded documents"""
    if not q or q.strip() == "":
        return JSONResponse({"status": "error", "answer": "Please enter a question"})
    
    if vector_db.vector_count == 0:
        return JSONResponse({"status": "error", "answer": "No documents loaded in the system."})
    
    context, error = vector_db.search(q, k=3)
    
    if error:
        return JSONResponse({"status": "error", "answer": error})
    
    if not context or context.strip() == "":
        return JSONResponse({"status": "success", "answer": "I have no knowledge about this topic."})
    
    # Import LLM lazily to avoid loading heavy model during import/startup
    from app.engine import get_answer
    answer = get_answer(q, context)
    
    return JSONResponse({
        "status": "success",
        "answer": answer,
        "context_used": context[:150] + "..." if len(context) > 150 else context
    })

@app.get("/status")
async def get_status():
    """Get database status"""
    return JSONResponse({
        "documents_loaded": len(set(meta["doc"] for meta in vector_db.doc_metadata.values())) if vector_db.doc_metadata else 0,
        "total_chunks": vector_db.vector_count,
        "ready": vector_db.vector_count > 0
    })