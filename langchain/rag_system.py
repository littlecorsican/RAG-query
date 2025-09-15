"""
LangChain-based RAG System
A comprehensive Retrieval-Augmented Generation system using LangChain framework.
"""

import os
import logging
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader, 
    PyPDFLoader, 
    Docx2txtLoader,
    WebBaseLoader,
    DirectoryLoader
)
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LangChainRAGSystem:
    """
    A comprehensive RAG system built with LangChain.
    Supports multiple document types, embedding models, and LLM providers.
    """
    
    def __init__(
        self,
        persist_directory: str = "./chroma_db_langchain",
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        use_openai: bool = False,
        openai_model: str = "gpt-3.5-turbo",
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """
        Initialize the LangChain RAG system.
        
        Args:
            persist_directory: Directory to persist the vector database
            embedding_model: HuggingFace embedding model name
            use_openai: Whether to use OpenAI for embeddings and LLM
            openai_model: OpenAI model name
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
        """
        self.persist_directory = persist_directory
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.use_openai = use_openai
        
        # Initialize embeddings
        if use_openai and os.getenv("OPENAI_API_KEY"):
            self.embeddings = OpenAIEmbeddings()
            self.llm = ChatOpenAI(
                model=openai_model,
                temperature=0.7,
                max_tokens=1000
            )
            logger.info(f"Using OpenAI embeddings and {openai_model}")
        else:
            self.embeddings = HuggingFaceEmbeddings(
                model_name=embedding_model,
                model_kwargs={'device': 'cpu'}
            )
            # Use a simple template-based response for non-OpenAI setup
            self.llm = None
            logger.info(f"Using HuggingFace embeddings: {embedding_model}")
        
        # Initialize text splitter
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        # Initialize vector store
        self.vectorstore = None
        self.retrieval_chain = None
        self.conversation_chain = None
        self.memory = ConversationBufferMemory(
            memory_key="chat_history",
            return_messages=True
        )
        
        # Load existing vector store if it exists
        self._load_vectorstore()
    
    def _load_vectorstore(self):
        """Load existing vector store or create a new one."""
        try:
            if os.path.exists(self.persist_directory):
                self.vectorstore = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings
                )
                logger.info(f"Loaded existing vector store from {self.persist_directory}")
            else:
                # Create a new vector store with sample documents
                self.vectorstore = Chroma(
                    persist_directory=self.persist_directory,
                    embedding_function=self.embeddings
                )
                self._add_sample_documents()
                logger.info(f"Created new vector store at {self.persist_directory}")
        except Exception as e:
            logger.error(f"Error loading vector store: {e}")
            self.vectorstore = Chroma(
                persist_directory=self.persist_directory,
                embedding_function=self.embeddings
            )
    
    def _add_sample_documents(self):
        """Add sample documents to the vector store."""
        sample_docs = [
            {
                "title": "Introduction to Machine Learning",
                "content": """
                Machine Learning (ML) is a subset of artificial intelligence (AI) that focuses on the development of algorithms and statistical models that enable computer systems to improve their performance on a specific task through experience, without being explicitly programmed.

                Key concepts in machine learning include:
                - Supervised Learning: Learning with labeled training data
                - Unsupervised Learning: Finding patterns in data without labels
                - Reinforcement Learning: Learning through interaction with an environment
                - Deep Learning: Using neural networks with multiple layers

                Popular machine learning algorithms include linear regression, decision trees, random forests, support vector machines, and neural networks. The choice of algorithm depends on the nature of the problem, the size of the dataset, and the desired accuracy.
                """
            },
            {
                "title": "Natural Language Processing Fundamentals",
                "content": """
                Natural Language Processing (NLP) is a field of artificial intelligence that focuses on the interaction between computers and humans through natural language. The ultimate objective of NLP is to read, decipher, understand, and make sense of human language in a valuable way.

                Core NLP tasks include:
                - Tokenization: Breaking text into individual words or tokens
                - Part-of-speech tagging: Identifying grammatical roles of words
                - Named entity recognition: Identifying proper nouns and entities
                - Sentiment analysis: Determining emotional tone of text
                - Machine translation: Converting text from one language to another
                - Question answering: Providing answers to questions based on text

                Modern NLP heavily relies on transformer models like BERT, GPT, and T5, which have revolutionized the field by achieving state-of-the-art results on many tasks.
                """
            },
            {
                "title": "Vector Databases and Embeddings",
                "content": """
                Vector databases are specialized databases designed to store and query high-dimensional vectors efficiently. They are essential for modern AI applications that rely on embeddings - numerical representations of text, images, or other data.

                Key concepts:
                - Embeddings: Dense vector representations that capture semantic meaning
                - Similarity search: Finding vectors that are most similar to a query vector
                - Indexing: Efficient data structures for fast vector retrieval
                - Approximate nearest neighbor (ANN) search: Fast but approximate similarity search

                Popular vector databases include ChromaDB, Pinecone, Weaviate, and Qdrant. These databases support operations like similarity search, filtering, and real-time updates, making them ideal for RAG (Retrieval-Augmented Generation) systems.

                Embeddings are typically generated using pre-trained models like Sentence Transformers, which convert text into high-dimensional vectors that preserve semantic relationships.
                """
            },
            {
                "title": "Retrieval-Augmented Generation (RAG)",
                "content": """
                Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval with text generation to create more accurate and contextually relevant responses. RAG systems first retrieve relevant documents from a knowledge base, then use this information to generate responses.

                RAG workflow:
                1. Document ingestion: Convert documents into searchable format
                2. Embedding generation: Create vector representations of documents
                3. Vector storage: Store embeddings in a vector database
                4. Query processing: Convert user queries to embeddings
                5. Retrieval: Find most relevant documents using similarity search
                6. Generation: Use retrieved context to generate responses

                Benefits of RAG:
                - Reduces hallucination by grounding responses in retrieved facts
                - Enables access to up-to-date information
                - Allows for domain-specific knowledge integration
                - Improves answer quality and relevance

                RAG is widely used in chatbots, question-answering systems, and AI assistants.
                """
            },
            {
                "title": "Python for Data Science",
                "content": """
                Python has become the de facto language for data science due to its simplicity, extensive libraries, and strong community support. The Python ecosystem provides powerful tools for data manipulation, analysis, and machine learning.

                Essential Python libraries for data science:
                - NumPy: Numerical computing with arrays and matrices
                - Pandas: Data manipulation and analysis with DataFrames
                - Matplotlib/Seaborn: Data visualization and plotting
                - Scikit-learn: Machine learning algorithms and tools
                - TensorFlow/PyTorch: Deep learning frameworks
                - Jupyter: Interactive development environment

                Python's advantages for data science:
                - Easy to learn and read syntax
                - Extensive library ecosystem
                - Strong community and documentation
                - Integration with other languages and tools
                - Excellent support for statistical analysis and visualization

                Best practices include using virtual environments, following PEP 8 style guidelines, and leveraging Jupyter notebooks for exploratory data analysis.
                """
            }
        ]
        
        documents = []
        for doc in sample_docs:
            documents.append(Document(
                page_content=doc["content"],
                metadata={"title": doc["title"], "source": "sample"}
            ))
        
        if documents:
            self.vectorstore.add_documents(documents)
            self.vectorstore.persist()
            logger.info(f"Added {len(documents)} sample documents")
    
    def add_document_from_text(self, title: str, content: str, source: str = "manual") -> bool:
        """
        Add a document from text content.
        
        Args:
            title: Document title
            content: Document content
            source: Document source
            
        Returns:
            bool: Success status
        """
        try:
            document = Document(
                page_content=content,
                metadata={"title": title, "source": source}
            )
            
            # Split the document into chunks
            chunks = self.text_splitter.split_documents([document])
            
            # Add to vector store
            self.vectorstore.add_documents(chunks)
            self.vectorstore.persist()
            
            logger.info(f"Added document '{title}' with {len(chunks)} chunks")
            return True
            
        except Exception as e:
            logger.error(f"Error adding document: {e}")
            return False
    
    def add_document_from_file(self, file_path: str) -> bool:
        """
        Add a document from a file.
        
        Args:
            file_path: Path to the file
            
        Returns:
            bool: Success status
        """
        try:
            file_path = Path(file_path)
            
            # Load document based on file type
            if file_path.suffix.lower() == '.pdf':
                loader = PyPDFLoader(str(file_path))
            elif file_path.suffix.lower() in ['.docx', '.doc']:
                loader = Docx2txtLoader(str(file_path))
            elif file_path.suffix.lower() == '.txt':
                loader = TextLoader(str(file_path))
            else:
                logger.error(f"Unsupported file type: {file_path.suffix}")
                return False
            
            documents = loader.load()
            
            # Add metadata
            for doc in documents:
                doc.metadata.update({
                    "source": str(file_path),
                    "title": file_path.stem
                })
            
            # Split documents into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            # Add to vector store
            self.vectorstore.add_documents(chunks)
            self.vectorstore.persist()
            
            logger.info(f"Added document from {file_path} with {len(chunks)} chunks")
            return True
            
        except Exception as e:
            logger.error(f"Error adding document from file: {e}")
            return False
    
    def add_documents_from_directory(self, directory_path: str) -> int:
        """
        Add all supported documents from a directory.
        
        Args:
            directory_path: Path to the directory
            
        Returns:
            int: Number of documents added
        """
        try:
            directory_path = Path(directory_path)
            
            # Load all supported files
            loader = DirectoryLoader(
                str(directory_path),
                glob="**/*.txt",
                loader_cls=TextLoader,
                show_progress=True
            )
            
            documents = loader.load()
            
            # Add metadata
            for doc in documents:
                doc.metadata.update({
                    "source": doc.metadata.get("source", "directory"),
                    "title": Path(doc.metadata.get("source", "")).stem
                })
            
            # Split documents into chunks
            chunks = self.text_splitter.split_documents(documents)
            
            # Add to vector store
            self.vectorstore.add_documents(chunks)
            self.vectorstore.persist()
            
            logger.info(f"Added {len(documents)} documents from {directory_path}")
            return len(documents)
            
        except Exception as e:
            logger.error(f"Error adding documents from directory: {e}")
            return 0
    
    def search_documents(self, query: str, k: int = 4) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            k: Number of documents to retrieve
            
        Returns:
            List of relevant documents with metadata
        """
        try:
            # Perform similarity search
            docs = self.vectorstore.similarity_search_with_score(query, k=k)
            
            results = []
            for doc, score in docs:
                results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score)
                })
            
            return results
            
        except Exception as e:
            logger.error(f"Error searching documents: {e}")
            return []
    
    def generate_answer(self, query: str, k: int = 4) -> Dict[str, Any]:
        """
        Generate an answer using RAG.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            Dictionary containing answer and retrieved documents
        """
        try:
            if self.llm is None:
                # Fallback to template-based response
                return self._generate_template_answer(query, k)
            
            # Create retrieval chain if not exists
            if self.retrieval_chain is None:
                retriever = self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": k}
                )
                
                # Create custom prompt template
                prompt_template = """Use the following pieces of context to answer the question at the end. If you don't know the answer based on the context, just say that you don't know, don't try to make up an answer.

                Context:
                {context}

                Question: {question}

                Answer:"""
                
                PROMPT = PromptTemplate(
                    template=prompt_template,
                    input_variables=["context", "question"]
                )
                
                self.retrieval_chain = RetrievalQA.from_chain_type(
                    llm=self.llm,
                    chain_type="stuff",
                    retriever=retriever,
                    chain_type_kwargs={"prompt": PROMPT},
                    return_source_documents=True
                )
            
            # Generate answer
            result = self.retrieval_chain({"query": query})
            
            # Format retrieved documents
            retrieved_docs = []
            for doc in result["source_documents"]:
                retrieved_docs.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata
                })
            
            return {
                "answer": result["result"],
                "retrieved_documents": retrieved_docs,
                "query": query
            }
            
        except Exception as e:
            logger.error(f"Error generating answer: {e}")
            return {
                "answer": f"Error generating answer: {str(e)}",
                "retrieved_documents": [],
                "query": query
            }
    
    def _generate_template_answer(self, query: str, k: int = 4) -> Dict[str, Any]:
        """
        Generate a template-based answer when LLM is not available.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            Dictionary containing answer and retrieved documents
        """
        # Search for relevant documents
        docs = self.search_documents(query, k)
        
        if not docs:
            return {
                "answer": "I couldn't find any relevant information to answer your question.",
                "retrieved_documents": [],
                "query": query
            }
        
        # Create a simple answer based on retrieved documents
        answer_parts = []
        answer_parts.append(f"Based on the retrieved documents, here's what I found about your query: '{query}'\n\n")
        
        for i, doc in enumerate(docs, 1):
            title = doc["metadata"].get("title", "Unknown")
            content = doc["content"][:500] + "..." if len(doc["content"]) > 500 else doc["content"]
            answer_parts.append(f"**{i}. {title}**\n{content}\n\n")
        
        answer_parts.append("This information is based on the most relevant documents found in the knowledge base.")
        
        return {
            "answer": "\n".join(answer_parts),
            "retrieved_documents": docs,
            "query": query
        }
    
    def get_conversation_answer(self, query: str, k: int = 4) -> Dict[str, Any]:
        """
        Generate an answer with conversation memory.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            Dictionary containing answer and chat history
        """
        try:
            if self.llm is None:
                # Fallback to regular answer without memory
                result = self.generate_answer(query, k)
                return {
                    "answer": result["answer"],
                    "chat_history": [],
                    "query": query
                }
            
            # Create conversation chain if not exists
            if self.conversation_chain is None:
                retriever = self.vectorstore.as_retriever(
                    search_type="similarity",
                    search_kwargs={"k": k}
                )
                
                self.conversation_chain = ConversationalRetrievalChain.from_llm(
                    llm=self.llm,
                    retriever=retriever,
                    memory=self.memory,
                    return_source_documents=True
                )
            
            # Generate answer with conversation context
            result = self.conversation_chain({"question": query})
            
            return {
                "answer": result["answer"],
                "chat_history": self.memory.chat_memory.messages,
                "query": query
            }
            
        except Exception as e:
            logger.error(f"Error generating conversation answer: {e}")
            return {
                "answer": f"Error generating answer: {str(e)}",
                "chat_history": [],
                "query": query
            }
    
    def clear_memory(self):
        """Clear conversation memory."""
        self.memory.clear()
        logger.info("Conversation memory cleared")
    
    def get_document_count(self) -> int:
        """Get the total number of documents in the vector store."""
        try:
            # This is a simple way to get document count
            # In a real implementation, you might want to track this separately
            return self.vectorstore._collection.count()
        except:
            return 0
    
    def get_all_documents(self) -> List[Dict[str, Any]]:
        """
        Get all documents from the vector store.
        
        Returns:
            List of all documents with metadata
        """
        try:
            # Get all documents (this might be expensive for large collections)
            docs = self.vectorstore.similarity_search("", k=1000)  # Large k to get many docs
            
            results = []
            seen_content = set()
            
            for doc in docs:
                content_hash = hash(doc.page_content)
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    results.append({
                        "content": doc.page_content,
                        "metadata": doc.metadata
                    })
            
            return results
            
        except Exception as e:
            logger.error(f"Error getting all documents: {e}")
            return []
