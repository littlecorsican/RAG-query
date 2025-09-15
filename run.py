#!/usr/bin/env python3
"""
Simple script to run the RAG Query App
"""

import os
import sys
import subprocess

def check_requirements():
    """Check if required packages are installed"""
    try:
        import fastapi
        import uvicorn
        import sentence_transformers
        import chromadb
        print("✅ All required packages are installed")
        return True
    except ImportError as e:
        print(f"❌ Missing package: {e}")
        print("Please install requirements: pip install -r requirements.txt")
        return False

def main():
    """Main function to run the app"""
    print("🚀 Starting RAG Query App...")
    print("=" * 50)
    
    # Check if requirements are met
    if not check_requirements():
        sys.exit(1)
    
    # Check if .env file exists
    if not os.path.exists('.env'):
        print("⚠️  No .env file found. The app will work without OpenAI API key.")
        print("   For better text generation, create a .env file with your OpenAI API key.")
        print("   See env_example.txt for reference.")
        print()
    
    # Run the app
    try:
        print("🌐 Starting web server...")
        print("📱 Open your browser to: http://localhost:8000")
        print("🛑 Press Ctrl+C to stop the server")
        print("=" * 50)
        
        # Import and run the app
        from app import app
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
        
    except KeyboardInterrupt:
        print("\n👋 Shutting down RAG Query App...")
    except Exception as e:
        print(f"❌ Error starting the app: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
