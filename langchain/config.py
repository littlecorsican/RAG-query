"""
Configuration settings for the LangChain RAG System.
"""

import os
from typing import Optional
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Configuration class for the LangChain RAG system."""
    
    # OpenAI Configuration
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-3.5-turbo")
    
    # Embedding Configuration
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # Vector Database Configuration
    PERSIST_DIRECTORY: str = os.getenv("PERSIST_DIRECTORY", "./chroma_db_langchain")
    
    # Text Chunking Configuration
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    
    # Server Configuration
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    
    # Logging Configuration
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
    
    # File Upload Configuration
    MAX_FILE_SIZE: int = 10 * 1024 * 1024  # 10MB
    ALLOWED_EXTENSIONS: set = {'.txt', '.pdf', '.docx', '.doc'}
    
    # Supported file types for document loading
    SUPPORTED_FILE_TYPES: dict = {
        '.txt': 'TextLoader',
        '.pdf': 'PyPDFLoader',
        '.docx': 'Docx2txtLoader',
        '.doc': 'Docx2txtLoader'
    }
    
    @classmethod
    def is_openai_available(cls) -> bool:
        """Check if OpenAI API key is available."""
        return bool(cls.OPENAI_API_KEY)
    
    @classmethod
    def get_embedding_provider(cls) -> str:
        """Get the embedding provider being used."""
        return "OpenAI" if cls.is_openai_available() else "HuggingFace"
    
    @classmethod
    def validate_config(cls) -> list:
        """Validate configuration and return any issues."""
        issues = []
        
        if cls.CHUNK_SIZE <= 0:
            issues.append("CHUNK_SIZE must be positive")
        
        if cls.CHUNK_OVERLAP < 0:
            issues.append("CHUNK_OVERLAP must be non-negative")
        
        if cls.CHUNK_OVERLAP >= cls.CHUNK_SIZE:
            issues.append("CHUNK_OVERLAP must be less than CHUNK_SIZE")
        
        if cls.PORT <= 0 or cls.PORT > 65535:
            issues.append("PORT must be between 1 and 65535")
        
        return issues


# Create a global config instance
config = Config()
