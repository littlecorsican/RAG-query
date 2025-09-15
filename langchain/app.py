"""
LangChain RAG Web Application
A FastAPI-based web application for the LangChain RAG system.
"""

import os
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import uvicorn

from rag_system import LangChainRAGSystem

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="LangChain RAG System",
    description="A comprehensive Retrieval-Augmented Generation system using LangChain",
    version="1.0.0"
)

# Create directories
os.makedirs("static", exist_ok=True)
os.makedirs("templates", exist_ok=True)

# Mount static files
app.mount("/static", StaticFiles(directory="static"), name="static")

# Initialize templates
templates = Jinja2Templates(directory="templates")

# Initialize RAG system
rag_system = None

# Pydantic models
class QueryRequest(BaseModel):
    query: str
    k: int = 4
    use_conversation: bool = False

class DocumentRequest(BaseModel):
    title: str
    content: str
    source: str = "manual"

class QueryResponse(BaseModel):
    answer: str
    retrieved_documents: List[Dict[str, Any]]
    query: str
    chat_history: Optional[List[Dict[str, Any]]] = None

class DocumentResponse(BaseModel):
    success: bool
    message: str
    document_count: int

class SearchResponse(BaseModel):
    documents: List[Dict[str, Any]]
    query: str
    total_results: int


@app.on_event("startup")
async def startup_event():
    """Initialize the RAG system on startup."""
    global rag_system
    try:
        # Check if OpenAI API key is available
        use_openai = bool(os.getenv("OPENAI_API_KEY"))
        
        rag_system = LangChainRAGSystem(
            persist_directory="./chroma_db_langchain",
            use_openai=use_openai,
            chunk_size=1000,
            chunk_overlap=200
        )
        
        logger.info("LangChain RAG system initialized successfully")
        if use_openai:
            logger.info("OpenAI integration enabled")
        else:
            logger.info("Using HuggingFace embeddings (OpenAI not configured)")
            
    except Exception as e:
        logger.error(f"Failed to initialize RAG system: {e}")
        raise


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main web interface."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the RAG system for an answer.
    
    Args:
        request: Query request with question and parameters
        
    Returns:
        QueryResponse with answer and retrieved documents
    """
    try:
        if not rag_system:
            raise HTTPException(status_code=500, detail="RAG system not initialized")
        
        if request.use_conversation:
            result = rag_system.get_conversation_answer(request.query, request.k)
            return QueryResponse(
                answer=result["answer"],
                retrieved_documents=result.get("retrieved_documents", []),
                query=result["query"],
                chat_history=result.get("chat_history", [])
            )
        else:
            result = rag_system.generate_answer(request.query, request.k)
            return QueryResponse(
                answer=result["answer"],
                retrieved_documents=result["retrieved_documents"],
                query=result["query"]
            )
            
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/search", response_model=SearchResponse)
async def search_documents(query: str = Form(...), k: int = Form(4)):
    """
    Search for relevant documents without generating an answer.
    
    Args:
        query: Search query
        k: Number of documents to retrieve
        
    Returns:
        SearchResponse with relevant documents
    """
    try:
        if not rag_system:
            raise HTTPException(status_code=500, detail="RAG system not initialized")
        
        documents = rag_system.search_documents(query, k)
        
        return SearchResponse(
            documents=documents,
            query=query,
            total_results=len(documents)
        )
        
    except Exception as e:
        logger.error(f"Error searching documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/documents", response_model=DocumentResponse)
async def add_document(request: DocumentRequest):
    """
    Add a new document to the RAG system.
    
    Args:
        request: Document request with title and content
        
    Returns:
        DocumentResponse with success status
    """
    try:
        if not rag_system:
            raise HTTPException(status_code=500, detail="RAG system not initialized")
        
        success = rag_system.add_document_from_text(
            title=request.title,
            content=request.content,
            source=request.source
        )
        
        if success:
            document_count = rag_system.get_document_count()
            return DocumentResponse(
                success=True,
                message=f"Document '{request.title}' added successfully",
                document_count=document_count
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to add document")
            
    except Exception as e:
        logger.error(f"Error adding document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/documents/upload", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload and add a document file to the RAG system.
    
    Args:
        file: Uploaded file
        
    Returns:
        DocumentResponse with success status
    """
    try:
        if not rag_system:
            raise HTTPException(status_code=500, detail="RAG system not initialized")
        
        # Check file type
        allowed_extensions = {'.txt', '.pdf', '.docx', '.doc'}
        file_extension = Path(file.filename).suffix.lower()
        
        if file_extension not in allowed_extensions:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
            )
        
        # Save uploaded file temporarily
        temp_path = f"temp_{file.filename}"
        with open(temp_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        try:
            # Add document to RAG system
            success = rag_system.add_document_from_file(temp_path)
            
            if success:
                document_count = rag_system.get_document_count()
                return DocumentResponse(
                    success=True,
                    message=f"File '{file.filename}' uploaded and processed successfully",
                    document_count=document_count
                )
            else:
                raise HTTPException(status_code=500, detail="Failed to process uploaded file")
                
        finally:
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/documents", response_model=List[Dict[str, Any]])
async def get_all_documents():
    """
    Get all documents in the RAG system.
    
    Returns:
        List of all documents with metadata
    """
    try:
        if not rag_system:
            raise HTTPException(status_code=500, detail="RAG system not initialized")
        
        documents = rag_system.get_all_documents()
        return documents
        
    except Exception as e:
        logger.error(f"Error getting documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/stats")
async def get_system_stats():
    """
    Get system statistics.
    
    Returns:
        Dictionary with system statistics
    """
    try:
        if not rag_system:
            raise HTTPException(status_code=500, detail="RAG system not initialized")
        
        document_count = rag_system.get_document_count()
        use_openai = bool(os.getenv("OPENAI_API_KEY"))
        
        return {
            "document_count": document_count,
            "openai_enabled": use_openai,
            "embedding_model": "OpenAI" if use_openai else "HuggingFace",
            "chunk_size": rag_system.chunk_size,
            "chunk_overlap": rag_system.chunk_overlap
        }
        
    except Exception as e:
        logger.error(f"Error getting system stats: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/clear-memory")
async def clear_conversation_memory():
    """
    Clear the conversation memory.
    
    Returns:
        Success message
    """
    try:
        if not rag_system:
            raise HTTPException(status_code=500, detail="RAG system not initialized")
        
        rag_system.clear_memory()
        return {"message": "Conversation memory cleared successfully"}
        
    except Exception as e:
        logger.error(f"Error clearing memory: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
async def health_check():
    """
    Health check endpoint.
    
    Returns:
        Health status
    """
    return {
        "status": "healthy",
        "rag_system_initialized": rag_system is not None,
        "openai_configured": bool(os.getenv("OPENAI_API_KEY"))
    }


if __name__ == "__main__":
    # Load environment variables
    from dotenv import load_dotenv
    load_dotenv()
    
    # Run the application
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
