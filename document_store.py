import json
import os
from typing import List, Dict, Any
import uuid
from datetime import datetime

class DocumentStore:
    def __init__(self, storage_file: str = "documents.json"):
        """Initialize document store"""
        self.storage_file = storage_file
        self.documents = []
        self.load_documents()
    
    def load_documents(self):
        """Load documents from storage file"""
        if os.path.exists(self.storage_file):
            try:
                with open(self.storage_file, 'r', encoding='utf-8') as f:
                    self.documents = json.load(f)
            except Exception as e:
                print(f"Error loading documents: {e}")
                self.documents = []
        else:
            self.documents = []
    
    def save_documents(self):
        """Save documents to storage file"""
        try:
            with open(self.storage_file, 'w', encoding='utf-8') as f:
                json.dump(self.documents, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Error saving documents: {e}")
    
    def add_document(self, title: str, content: str, source: str = "user") -> str:
        """Add a new document to the store"""
        doc_id = str(uuid.uuid4())
        document = {
            "id": doc_id,
            "title": title,
            "content": content,
            "source": source,
            "created_at": datetime.now().isoformat()
        }
        
        self.documents.append(document)
        self.save_documents()
        return doc_id
    
    def get_document(self, doc_id: str) -> Dict[str, Any]:
        """Get a specific document by ID"""
        for doc in self.documents:
            if doc["id"] == doc_id:
                return doc
        return None
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """Get all documents"""
        return self.documents.copy()
    
    def search_documents(self, query: str) -> List[Dict[str, Any]]:
        """Simple text search in documents"""
        query_lower = query.lower()
        results = []
        
        for doc in self.documents:
            if (query_lower in doc["title"].lower() or 
                query_lower in doc["content"].lower()):
                results.append(doc)
        
        return results
    
    def delete_document(self, doc_id: str) -> bool:
        """Delete a document by ID"""
        for i, doc in enumerate(self.documents):
            if doc["id"] == doc_id:
                del self.documents[i]
                self.save_documents()
                return True
        return False
    
    def initialize_sample_documents(self):
        """Initialize with sample documents for demonstration"""
        if self.documents:  # Don't reinitialize if documents already exist
            return
        
        sample_docs = [
            {
                "title": "Introduction to Machine Learning",
                "content": """Machine Learning (ML) is a subset of artificial intelligence (AI) that focuses on the development of algorithms and statistical models that enable computer systems to improve their performance on a specific task through experience, without being explicitly programmed.

Key concepts in machine learning include:
- Supervised Learning: Learning with labeled training data
- Unsupervised Learning: Finding patterns in data without labels
- Reinforcement Learning: Learning through interaction with an environment

Popular algorithms include linear regression, decision trees, neural networks, and support vector machines. Machine learning is widely used in applications such as image recognition, natural language processing, recommendation systems, and autonomous vehicles.""",
                "source": "sample"
            },
            {
                "title": "Natural Language Processing Basics",
                "content": """Natural Language Processing (NLP) is a field of artificial intelligence that focuses on the interaction between computers and humans through natural language. The ultimate objective of NLP is to read, decipher, understand, and make sense of human language in a valuable way.

Common NLP tasks include:
- Text Classification: Categorizing text into predefined classes
- Named Entity Recognition: Identifying and classifying named entities
- Sentiment Analysis: Determining the emotional tone of text
- Machine Translation: Translating text from one language to another
- Question Answering: Automatically answering questions posed in natural language

Modern NLP relies heavily on deep learning techniques, particularly transformer models like BERT, GPT, and T5, which have revolutionized the field by achieving state-of-the-art performance on many tasks.""",
                "source": "sample"
            },
            {
                "title": "Vector Databases and Embeddings",
                "content": """Vector databases are specialized databases designed to store and query high-dimensional vectors efficiently. They are essential for applications involving similarity search, recommendation systems, and retrieval-augmented generation (RAG).

Key concepts:
- Embeddings: Dense vector representations of text, images, or other data
- Similarity Search: Finding the most similar vectors to a query vector
- Indexing: Efficient data structures for fast vector search (e.g., HNSW, IVF)

Popular vector databases include:
- ChromaDB: Open-source, lightweight vector database
- Pinecone: Managed vector database service
- Weaviate: Open-source vector search engine
- Qdrant: High-performance vector database

Vector databases are particularly useful for RAG systems, where they store document embeddings and enable fast retrieval of relevant information for generating answers to user queries.""",
                "source": "sample"
            },
            {
                "title": "Retrieval-Augmented Generation (RAG)",
                "content": """Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation to create more accurate and contextually relevant responses. RAG systems work by first retrieving relevant documents or information from a knowledge base, then using that information to generate responses.

RAG Process:
1. Document Storage: Store documents in a searchable format
2. Embedding Generation: Convert documents to vector embeddings
3. Query Processing: Convert user queries to embeddings
4. Retrieval: Find most relevant documents using similarity search
5. Generation: Use retrieved context to generate answers

Benefits of RAG:
- Reduces hallucination in language models
- Provides up-to-date information
- Enables domain-specific knowledge integration
- Improves answer accuracy and relevance

RAG is widely used in chatbots, question-answering systems, and AI assistants where access to current or domain-specific information is crucial.""",
                "source": "sample"
            },
            {
                "title": "Python for Data Science",
                "content": """Python has become the de facto language for data science due to its simplicity, extensive libraries, and strong community support. Key libraries for data science include:

Core Libraries:
- NumPy: Fundamental package for numerical computing
- Pandas: Data manipulation and analysis
- Matplotlib/Seaborn: Data visualization
- Scikit-learn: Machine learning algorithms

Specialized Libraries:
- TensorFlow/PyTorch: Deep learning frameworks
- NLTK/spaCy: Natural language processing
- OpenCV: Computer vision
- Beautiful Soup: Web scraping

Python's ecosystem makes it easy to:
- Load and clean data from various sources
- Perform statistical analysis and visualization
- Build and train machine learning models
- Deploy models to production

The Jupyter notebook environment is particularly popular for data science workflows, allowing for interactive development and documentation of analysis processes.""",
                "source": "sample"
            }
        ]
        
        for doc_data in sample_docs:
            self.add_document(
                title=doc_data["title"],
                content=doc_data["content"],
                source=doc_data["source"]
            )
        
        print(f"Initialized with {len(sample_docs)} sample documents")
