"""
Run script for the LangChain RAG System.
This script provides an easy way to start the application with proper configuration.
"""

import os
import sys
import logging
import uvicorn
from pathlib import Path

# Add the current directory to Python path
sys.path.insert(0, str(Path(__file__).parent))

from config import config
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=getattr(logging, config.LOG_LEVEL.upper()),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)


def validate_environment():
    """Validate the environment and configuration."""
    logger.info("Validating environment...")
    
    # Check Python version
    if sys.version_info < (3, 8):
        logger.error("Python 3.8 or higher is required")
        sys.exit(1)
    
    # Validate configuration
    issues = config.validate_config()
    if issues:
        logger.error("Configuration issues found:")
        for issue in issues:
            logger.error(f"  - {issue}")
        sys.exit(1)
    
    # Check if OpenAI is configured
    if config.is_openai_available():
        logger.info("OpenAI API key found - advanced features enabled")
    else:
        logger.info("OpenAI API key not found - using HuggingFace embeddings")
        logger.info("To enable OpenAI features, set OPENAI_API_KEY in your .env file")
    
    # Create necessary directories
    os.makedirs(config.PERSIST_DIRECTORY, exist_ok=True)
    os.makedirs("static", exist_ok=True)
    os.makedirs("templates", exist_ok=True)
    
    logger.info("Environment validation completed successfully")


def print_startup_info():
    """Print startup information."""
    print("\n" + "="*60)
    print("🚀 LangChain RAG System")
    print("="*60)
    print(f"📊 Embedding Provider: {config.get_embedding_provider()}")
    print(f"🧠 Embedding Model: {config.EMBEDDING_MODEL}")
    print(f"📁 Vector Store: {config.PERSIST_DIRECTORY}")
    print(f"📝 Chunk Size: {config.CHUNK_SIZE}")
    print(f"🔄 Chunk Overlap: {config.CHUNK_OVERLAP}")
    print(f"🌐 Server: http://{config.HOST}:{config.PORT}")
    print("="*60)
    
    if config.is_openai_available():
        print("✅ OpenAI integration enabled")
        print(f"🤖 OpenAI Model: {config.OPENAI_MODEL}")
    else:
        print("⚠️  OpenAI not configured - using template-based responses")
        print("💡 To enable OpenAI features, add OPENAI_API_KEY to your .env file")
    
    print("="*60)
    print("📖 Open your browser and navigate to the URL above")
    print("🛑 Press Ctrl+C to stop the server")
    print("="*60 + "\n")


def main():
    """Main function to run the application."""
    try:
        # Validate environment
        validate_environment()
        
        # Print startup information
        print_startup_info()
        
        # Start the server
        uvicorn.run(
            "app:app",
            host=config.HOST,
            port=config.PORT,
            reload=True,
            log_level=config.LOG_LEVEL.lower(),
            access_log=True
        )
        
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
    except Exception as e:
        logger.error(f"Failed to start server: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
