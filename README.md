# RAG Query App

A comprehensive Retrieval-Augmented Generation (RAG) application built for learning purposes. This app demonstrates how to build a complete RAG system that can store documents, retrieve relevant information, and generate answers to user queries.

## 🚀 Features

- **Document Storage**: Store and manage text documents
- **Vector Search**: Use embeddings to find semantically similar documents
- **Question Answering**: Generate answers based on retrieved documents
- **Web Interface**: Beautiful, responsive web UI for easy interaction
- **Sample Data**: Pre-loaded with educational content about AI/ML topics
- **Flexible Generation**: Works with or without OpenAI API

## 🏗️ Architecture

The app consists of several key components:

### 1. Document Store (`document_store.py`)
- Manages document storage and retrieval
- JSON-based persistence
- Simple text search capabilities
- Sample document initialization

### 2. RAG System (`rag_system.py`)
- Handles embedding generation using Sentence Transformers
- Vector database operations with ChromaDB
- Document retrieval based on semantic similarity
- Answer generation (with optional OpenAI integration)

### 3. Web Application (`app.py`)
- FastAPI-based REST API
- Web interface for querying and document management
- Real-time document addition and browsing

### 4. Frontend (`templates/index.html`)
- Modern, responsive web interface
- Tabbed interface for different operations
- Real-time query processing and results display

## 📋 Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

## 🛠️ Installation

1. **Clone or download the project files**

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up environment variables (optional)**:
   ```bash
   # Copy the example environment file
   cp env_example.txt .env
   
   # Edit .env and add your OpenAI API key (optional)
   # The app works without it, but answers will be more basic
   ```

## 🚀 Running the Application

1. **Start the application**:
   ```bash
   python app.py
   ```

2. **Open your browser** and navigate to:
   ```
   http://localhost:8000
   ```

3. **Start querying!** The app comes pre-loaded with sample documents about:
   - Machine Learning basics
   - Natural Language Processing
   - Vector Databases and Embeddings
   - Retrieval-Augmented Generation
   - Python for Data Science

## 📖 How to Use

### Querying Documents
1. Go to the "Query Documents" tab
2. Enter your question in the text area
3. Select the number of documents to retrieve
4. Click "Search & Generate Answer"
5. View the generated answer and relevant documents

### Adding Documents
1. Go to the "Add Document" tab
2. Enter a title and content for your document
3. Click "Add Document"
4. The document will be automatically indexed and available for queries

### Browsing Documents
1. Go to the "Browse Documents" tab
2. View all documents in your collection
3. See document metadata like creation date and source

## 🔧 Configuration

### Environment Variables
- `OPENAI_API_KEY`: Your OpenAI API key for enhanced text generation (optional)

### Customization Options
- **Embedding Model**: Change the model in `rag_system.py` (line 20)
- **Vector Database**: Modify ChromaDB settings in `rag_system.py`
- **UI Styling**: Customize the CSS in `templates/index.html`

## 🧠 How RAG Works

1. **Document Ingestion**: Documents are stored and converted to vector embeddings
2. **Query Processing**: User queries are converted to embeddings
3. **Retrieval**: Similar documents are found using vector similarity search
4. **Generation**: Retrieved context is used to generate relevant answers

## 📚 Learning Objectives

This project demonstrates:

- **Vector Embeddings**: How to convert text to numerical representations
- **Similarity Search**: Finding relevant documents using cosine similarity
- **Document Processing**: Text preprocessing and chunking strategies
- **API Design**: Building RESTful APIs with FastAPI
- **Frontend Integration**: Connecting web interfaces to backend services
- **Database Operations**: Working with vector databases

## 🔍 Key Technologies

- **FastAPI**: Modern web framework for building APIs
- **Sentence Transformers**: Pre-trained embedding models
- **ChromaDB**: Vector database for similarity search
- **OpenAI API**: Advanced text generation (optional)
- **Bootstrap**: Responsive web UI framework
- **Jinja2**: Template engine for dynamic HTML

## 🚧 Extending the Application

### Possible Enhancements:
1. **Document Chunking**: Split large documents into smaller chunks
2. **Multiple Embedding Models**: Support different embedding strategies
3. **User Authentication**: Add user management and document ownership
4. **Advanced Search**: Implement filters, faceted search, etc.
5. **Export/Import**: Add document export and import functionality
6. **Analytics**: Track query patterns and document usage
7. **Multi-language Support**: Handle documents in different languages

### Code Structure for Extensions:
```
rag-query/
├── app.py                 # Main FastAPI application
├── rag_system.py         # Core RAG functionality
├── document_store.py     # Document management
├── templates/
│   └── index.html       # Web interface
├── requirements.txt     # Dependencies
└── README.md           # This file
```

## 🐛 Troubleshooting

### Common Issues:

1. **Port already in use**:
   ```bash
   # Change the port in app.py (line 75)
   uvicorn.run(app, host="0.0.0.0", port=8001)
   ```

2. **ChromaDB permission errors**:
   ```bash
   # Ensure write permissions in the project directory
   chmod 755 ./chroma_db
   ```

3. **OpenAI API errors**:
   - Check your API key is valid
   - Ensure you have sufficient credits
   - The app works without OpenAI (uses template-based generation)

4. **Memory issues with large documents**:
   - Consider implementing document chunking
   - Reduce the number of documents or their size

## 📄 License

This project is created for educational purposes. Feel free to use, modify, and distribute as needed.

## 🤝 Contributing

This is a learning project, but suggestions and improvements are welcome! Consider:
- Adding new features
- Improving the UI/UX
- Optimizing performance
- Adding tests
- Improving documentation

## 📞 Support

If you encounter issues or have questions:
1. Check the troubleshooting section above
2. Review the code comments for implementation details
3. Experiment with the sample documents to understand the system

Happy learning! 🎓
