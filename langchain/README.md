# LangChain RAG System

A comprehensive Retrieval-Augmented Generation (RAG) system built with LangChain, featuring advanced document processing, vector search, and conversational AI capabilities.

## 🚀 Features

### Core RAG Capabilities
- **Document Ingestion**: Support for multiple file formats (TXT, PDF, DOCX, DOC)
- **Intelligent Chunking**: Recursive character text splitting with configurable parameters
- **Vector Embeddings**: Support for both OpenAI and HuggingFace embedding models
- **Semantic Search**: ChromaDB-powered vector similarity search
- **Answer Generation**: Context-aware response generation with retrieved documents

### Advanced Features
- **Conversation Memory**: Maintains chat history for contextual conversations
- **Multiple LLM Support**: OpenAI GPT models with fallback to template-based responses
- **Web Interface**: Modern, responsive web UI with real-time interactions
- **File Upload**: Drag-and-drop file upload with automatic processing
- **Document Management**: Browse, search, and manage your document collection

### Technical Features
- **LangChain Integration**: Built on the latest LangChain framework
- **Modular Architecture**: Clean separation of concerns with configurable components
- **Error Handling**: Robust error handling and logging throughout the system
- **Performance Optimized**: Efficient vector operations and caching

## 🏗️ Architecture

```
langchain/
├── app.py                 # FastAPI web application
├── rag_system.py         # Core LangChain RAG implementation
├── config.py             # Configuration management
├── run.py                # Application runner with validation
├── requirements.txt      # Python dependencies
├── env_example          # Environment configuration template
├── templates/
│   └── index.html       # Modern web interface
└── README.md            # This file
```

### Key Components

#### 1. LangChainRAGSystem (`rag_system.py`)
- **Document Loading**: Supports multiple file formats with LangChain loaders
- **Text Processing**: Recursive character text splitting for optimal chunking
- **Vector Store**: ChromaDB integration with persistent storage
- **Retrieval Chains**: Configurable retrieval and generation chains
- **Memory Management**: Conversation buffer memory for contextual responses

#### 2. Web Application (`app.py`)
- **REST API**: FastAPI-based endpoints for all operations
- **File Upload**: Multipart file upload with validation
- **Real-time Processing**: Asynchronous request handling
- **Error Handling**: Comprehensive error responses and logging

#### 3. Configuration (`config.py`)
- **Environment Management**: Centralized configuration with environment variables
- **Validation**: Configuration validation and error reporting
- **Flexibility**: Easy switching between OpenAI and HuggingFace models

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package installer)
- Optional: OpenAI API key for advanced features

## 🛠️ Installation

1. **Navigate to the langchain directory**:
   ```bash
   cd langchain
   ```

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   
   # On Windows
   venv\Scripts\activate
   
   # On macOS/Linux
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables** (optional):
   ```bash
   # Copy the example environment file
   cp env_example .env
   
   # Edit .env and add your OpenAI API key (optional)
   # The system works without it, but answers will be more basic
   ```

## 🚀 Running the Application

### Quick Start
```bash
python run.py
```

### Alternative Methods
```bash
# Direct FastAPI run
python app.py

# Using uvicorn directly
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

### Access the Application
Open your browser and navigate to:
```
http://localhost:8000
```

## 📖 How to Use

### 1. Query Documents
- Enter your question in the query interface
- Select the number of documents to retrieve
- Get AI-generated answers based on your document collection
- View retrieved documents with similarity scores

### 2. Conversation Mode
- Engage in contextual conversations with memory
- Previous messages are remembered for better context
- Clear conversation memory when needed
- Ideal for multi-turn discussions

### 3. Add Documents
- **Manual Entry**: Add documents by typing title and content
- **File Upload**: Upload TXT, PDF, DOCX, or DOC files
- **Automatic Processing**: Documents are automatically chunked and indexed
- **Real-time Updates**: Document count updates immediately

### 4. Browse Documents
- View all documents in your collection
- See document metadata and content previews
- Refresh to see latest additions
- Monitor your knowledge base

## 🔧 Configuration

### Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key for advanced features | None |
| `OPENAI_MODEL` | OpenAI model to use | `gpt-3.5-turbo` |
| `EMBEDDING_MODEL` | HuggingFace embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| `PERSIST_DIRECTORY` | Vector database storage location | `./chroma_db_langchain` |
| `CHUNK_SIZE` | Text chunk size for processing | `1000` |
| `CHUNK_OVERLAP` | Overlap between chunks | `200` |
| `HOST` | Server host | `0.0.0.0` |
| `PORT` | Server port | `8000` |
| `LOG_LEVEL` | Logging level | `INFO` |

### Customization Options

#### Embedding Models
```python
# In config.py or environment
EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"  # Better quality
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"  # Multilingual
```

#### Chunking Strategy
```python
# Adjust chunk size and overlap for your documents
CHUNK_SIZE = 1500      # Larger chunks for detailed documents
CHUNK_OVERLAP = 300    # More overlap for better context
```

#### Vector Database
```python
# Use different vector database backends
# Currently supports ChromaDB (default)
PERSIST_DIRECTORY = "./my_custom_vector_db"
```

## 🧠 How LangChain RAG Works

### 1. Document Processing Pipeline
```
Raw Document → Text Extraction → Chunking → Embedding Generation → Vector Storage
```

### 2. Query Processing Pipeline
```
User Query → Embedding Generation → Vector Search → Document Retrieval → Context Assembly → Answer Generation
```

### 3. LangChain Components Used
- **Document Loaders**: TextLoader, PyPDFLoader, Docx2txtLoader
- **Text Splitters**: RecursiveCharacterTextSplitter
- **Embeddings**: OpenAIEmbeddings, HuggingFaceEmbeddings
- **Vector Stores**: Chroma
- **Chains**: RetrievalQA, ConversationalRetrievalChain
- **Memory**: ConversationBufferMemory
- **LLMs**: ChatOpenAI with fallback templates

## 🔍 API Endpoints

### Query Endpoints
- `POST /api/query` - Generate answers with RAG
- `POST /api/search` - Search documents without generation
- `POST /api/query` (conversation mode) - Conversational queries with memory

### Document Management
- `POST /api/documents` - Add document from text
- `POST /api/documents/upload` - Upload and process file
- `GET /api/documents` - Get all documents
- `GET /api/stats` - Get system statistics

### System Management
- `POST /api/clear-memory` - Clear conversation memory
- `GET /api/health` - Health check

## 🚧 Advanced Usage

### Custom Document Processing
```python
from rag_system import LangChainRAGSystem

# Initialize with custom settings
rag = LangChainRAGSystem(
    persist_directory="./my_db",
    embedding_model="sentence-transformers/all-mpnet-base-v2",
    chunk_size=1500,
    chunk_overlap=300
)

# Add documents programmatically
rag.add_document_from_text(
    title="My Document",
    content="Document content here...",
    source="api"
)
```

### Batch Document Processing
```python
# Process multiple files from a directory
rag.add_documents_from_directory("./documents/")

# Process individual files
rag.add_document_from_file("document.pdf")
```

### Custom Retrieval Strategies
```python
# Search with custom parameters
results = rag.search_documents(
    query="your question",
    k=6  # Retrieve more documents
)

# Generate answers with conversation memory
result = rag.get_conversation_answer(
    query="follow-up question",
    k=4
)
```

## 🐛 Troubleshooting

### Common Issues

1. **Port already in use**:
   ```bash
   # Change port in .env file
   PORT=8001
   ```

2. **OpenAI API errors**:
   - Verify your API key is correct
   - Check your OpenAI account credits
   - The system works without OpenAI (uses template responses)

3. **Memory issues with large documents**:
   - Reduce chunk size: `CHUNK_SIZE=500`
   - Process documents in smaller batches
   - Use more efficient embedding models

4. **Slow embedding generation**:
   - Use GPU if available: `model_kwargs={'device': 'cuda'}`
   - Consider using smaller embedding models
   - Enable caching for repeated queries

5. **File upload errors**:
   - Check file size (max 10MB)
   - Verify file format is supported
   - Ensure proper file permissions

### Performance Optimization

1. **For Large Document Collections**:
   ```python
   # Use smaller chunks for better retrieval
   CHUNK_SIZE = 500
   CHUNK_OVERLAP = 100
   
   # Use more efficient embedding model
   EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
   ```

2. **For Better Answer Quality**:
   ```python
   # Use larger chunks for more context
   CHUNK_SIZE = 1500
   CHUNK_OVERLAP = 300
   
   # Use higher quality embedding model
   EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
   ```

## 🔄 Extending the System

### Adding New Document Types
```python
# In rag_system.py, extend the file type handling
SUPPORTED_FILE_TYPES = {
    '.txt': 'TextLoader',
    '.pdf': 'PyPDFLoader',
    '.docx': 'Docx2txtLoader',
    '.md': 'TextLoader',  # Add Markdown support
    '.html': 'WebBaseLoader'  # Add HTML support
}
```

### Custom Retrieval Strategies
```python
# Implement custom retrieval logic
def custom_retrieval(self, query: str, k: int = 4):
    # Custom similarity search with filters
    docs = self.vectorstore.similarity_search_with_score(
        query, 
        k=k,
        filter={"source": "specific_source"}
    )
    return docs
```

### Integration with Other Systems
```python
# Add web scraping capabilities
from langchain_community.document_loaders import WebBaseLoader

def add_webpage(self, url: str):
    loader = WebBaseLoader(url)
    documents = loader.load()
    # Process and add to vector store
```

## 📚 Learning Resources

### LangChain Documentation
- [LangChain Official Docs](https://python.langchain.com/)
- [LangChain Community](https://github.com/langchain-ai/langchain)
- [LangChain Cookbook](https://github.com/langchain-ai/langchain/tree/master/cookbook)

### RAG Best Practices
- [RAG Paper](https://arxiv.org/abs/2005.11401)
- [Vector Database Guide](https://www.pinecone.io/learn/vector-database/)
- [Embedding Models Comparison](https://www.sbert.net/docs/pretrained_models.html)

## 🤝 Contributing

This is a learning project, but contributions are welcome! Areas for improvement:

- **New Features**: Additional document types, advanced retrieval strategies
- **UI/UX**: Enhanced web interface, mobile responsiveness
- **Performance**: Optimization, caching, parallel processing
- **Testing**: Unit tests, integration tests, performance benchmarks
- **Documentation**: API documentation, tutorials, examples

## 📄 License

This project is created for educational purposes. Feel free to use, modify, and distribute as needed.

## 🆘 Support

If you encounter issues:

1. Check the troubleshooting section above
2. Review the logs for error messages
3. Verify your configuration settings
4. Test with the sample documents first
5. Check the LangChain documentation for component-specific issues

## 🎯 Next Steps

After setting up the basic system, consider:

1. **Adding Authentication**: User management and document ownership
2. **Advanced Retrieval**: Hybrid search, reranking, query expansion
3. **Multi-modal Support**: Images, audio, video processing
4. **Deployment**: Docker containers, cloud deployment
5. **Monitoring**: Analytics, performance metrics, usage tracking

Happy building with LangChain! 🚀
