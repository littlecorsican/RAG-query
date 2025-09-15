from fastapi import FastAPI, Request, Form, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import uvicorn
import os
from dotenv import load_dotenv
from typing import List, Dict, Any
import json

from rag_system import RAGSystem
from document_store import DocumentStore

# Load environment variables
load_dotenv()

app = FastAPI(title="RAG Query App", description="A sample RAG application for learning purposes")

# Mount static files and templates
templates = Jinja2Templates(directory="templates")

# Initialize RAG system
rag_system = RAGSystem()
document_store = DocumentStore()

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Home page with query interface"""
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/query")
async def query_rag(
    question: str = Form(...),
    num_results: int = Form(5)
):
    """Process a query using the RAG system"""
    try:
        # Get relevant documents
        relevant_docs = rag_system.retrieve_documents(question, num_results)
        
        # Generate answer
        answer = rag_system.generate_answer(question, relevant_docs)
        
        return {
            "question": question,
            "answer": answer,
            "relevant_documents": relevant_docs,
            "num_results": num_results
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/documents")
async def get_documents():
    """Get all documents in the store"""
    try:
        documents = document_store.get_all_documents()
        return {"documents": documents}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/add-document")
async def add_document(
    title: str = Form(...),
    content: str = Form(...)
):
    """Add a new document to the store"""
    try:
        doc_id = document_store.add_document(title, content)
        # Rebuild the RAG system with new documents
        rag_system.rebuild_index()
        return {"message": "Document added successfully", "document_id": doc_id}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "RAG Query App is running"}

if __name__ == "__main__":
    # Initialize with sample documents
    print("Initializing RAG system with sample documents...")
    document_store.initialize_sample_documents()
    rag_system.rebuild_index()
    
    print("Starting RAG Query App...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
