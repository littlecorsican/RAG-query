import os
import json
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import openai
from dotenv import load_dotenv

from document_store import DocumentStore

load_dotenv()

class RAGSystem:
    def __init__(self):
        """Initialize the RAG system with embedding model and vector database"""
        self.document_store = DocumentStore()
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize ChromaDB
        self.chroma_client = chromadb.Client(Settings(
            chroma_db_impl="duckdb+parquet",
            persist_directory="./chroma_db"
        ))
        
        # Get or create collection
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Initialize OpenAI (optional - for better generation)
        openai.api_key = os.getenv("OPENAI_API_KEY")
        
    def rebuild_index(self):
        """Rebuild the vector index with all documents"""
        print("Rebuilding vector index...")
        
        # Clear existing collection
        try:
            self.chroma_client.delete_collection("documents")
        except:
            pass
        
        self.collection = self.chroma_client.create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Get all documents
        documents = self.document_store.get_all_documents()
        
        if not documents:
            print("No documents found to index")
            return
        
        # Prepare data for indexing
        ids = []
        texts = []
        metadatas = []
        
        for doc in documents:
            ids.append(doc['id'])
            texts.append(doc['content'])
            metadatas.append({
                'title': doc['title'],
                'source': doc.get('source', 'unknown')
            })
        
        # Generate embeddings and add to collection
        embeddings = self.embedding_model.encode(texts).tolist()
        
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas
        )
        
        print(f"Indexed {len(documents)} documents")
    
    def retrieve_documents(self, query: str, num_results: int = 5) -> List[Dict[str, Any]]:
        """Retrieve relevant documents for a query"""
        # Generate query embedding
        query_embedding = self.embedding_model.encode([query]).tolist()[0]
        
        # Search in vector database
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=num_results
        )
        
        # Format results
        relevant_docs = []
        if results['documents'] and results['documents'][0]:
            for i, doc in enumerate(results['documents'][0]):
                relevant_docs.append({
                    'content': doc,
                    'title': results['metadatas'][0][i]['title'],
                    'source': results['metadatas'][0][i]['source'],
                    'similarity_score': 1 - results['distances'][0][i]  # Convert distance to similarity
                })
        
        return relevant_docs
    
    def generate_answer(self, question: str, relevant_docs: List[Dict[str, Any]]) -> str:
        """Generate an answer using retrieved documents"""
        if not relevant_docs:
            return "I couldn't find any relevant information to answer your question."
        
        # Prepare context from relevant documents
        context = "\n\n".join([
            f"Title: {doc['title']}\nContent: {doc['content']}"
            for doc in relevant_docs
        ])
        
        # Create prompt
        prompt = f"""Based on the following context, please answer the question. If the answer cannot be found in the context, say so.

Context:
{context}

Question: {question}

Answer:"""
        
        # Try to use OpenAI if available, otherwise use a simple template
        if openai.api_key:
            try:
                response = openai.ChatCompletion.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a helpful assistant that answers questions based on provided context."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=500,
                    temperature=0.7
                )
                return response.choices[0].message.content.strip()
            except Exception as e:
                print(f"OpenAI API error: {e}")
                return self._generate_simple_answer(question, relevant_docs)
        else:
            return self._generate_simple_answer(question, relevant_docs)
    
    def _generate_simple_answer(self, question: str, relevant_docs: List[Dict[str, Any]]) -> str:
        """Generate a simple answer without OpenAI"""
        if not relevant_docs:
            return "I couldn't find any relevant information to answer your question."
        
        # Simple template-based answer
        answer = f"Based on the available information:\n\n"
        
        for i, doc in enumerate(relevant_docs[:3], 1):  # Use top 3 documents
            answer += f"{i}. From '{doc['title']}': {doc['content'][:200]}...\n\n"
        
        answer += f"This information should help answer your question: {question}"
        
        return answer
