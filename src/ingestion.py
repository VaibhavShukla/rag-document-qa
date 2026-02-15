"""
Document Ingestion Pipeline
Loads PDFs, chunks them, generates embeddings, stores in ChromaDB
"""

import os
from pathlib import Path
from typing import List
import chromadb
from chromadb.config import Settings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Fixed!
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class DocumentIngestion:
    def __init__(self, documents_path: str = "documents", persist_directory: str = "data/chromadb"):
        self.documents_path = Path(documents_path)
        self.persist_directory = persist_directory
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-ada-002",
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
    def load_documents(self) -> List:
        """Load all PDF documents from documents directory"""
        print(f"📁 Loading documents from {self.documents_path}...")
        documents = []
        
        pdf_files = list(self.documents_path.glob("*.pdf"))
        if not pdf_files:
            print("⚠️  No PDF files found in documents/ directory")
            return documents
            
        for pdf_file in pdf_files:
            print(f"  📄 Loading {pdf_file.name}...")
            try:
                loader = PyPDFLoader(str(pdf_file))
                docs = loader.load()
                documents.extend(docs)
                print(f"    ✅ Loaded {len(docs)} pages")
            except Exception as e:
                print(f"    ❌ Error loading {pdf_file.name}: {e}")
                
        print(f"✅ Total documents loaded: {len(documents)}")
        return documents
    
    def chunk_documents(self, documents: List, chunk_size: int = 1000, chunk_overlap: int = 200) -> List:
        """Split documents into chunks"""
        print(f"\n✂️  Splitting documents into chunks...")
        print(f"   Chunk size: {chunk_size}, Overlap: {chunk_overlap}")
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
        
        chunks = text_splitter.split_documents(documents)
        print(f"✅ Created {len(chunks)} chunks")
        return chunks
    
    def create_vector_store(self, chunks: List):
        """Create vector store with embeddings"""
        print(f"\n🔢 Generating embeddings and creating vector store...")
        print(f"   This may take a few minutes for large documents...")
        
        try:
            # Create ChromaDB vector store
            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=self.embeddings,
                persist_directory=self.persist_directory
            )
            
            # Persist the database
            vector_store.persist()
            
            print(f"✅ Vector store created with {len(chunks)} embeddings")
            print(f"   Stored in: {self.persist_directory}")
            return vector_store
            
        except Exception as e:
            print(f"❌ Error creating vector store: {e}")
            raise
    
    def run_ingestion(self):
        """Run full ingestion pipeline"""
        print("=" * 60)
        print("🚀 STARTING DOCUMENT INGESTION PIPELINE")
        print("=" * 60)
        
        # Step 1: Load documents
        documents = self.load_documents()
        if not documents:
            print("\n⚠️  No documents to process. Add PDFs to documents/ folder.")
            return
        
        # Step 2: Chunk documents
        chunks = self.chunk_documents(documents)
        
        # Step 3: Create vector store
        vector_store = self.create_vector_store(chunks)
        
        print("\n" + "=" * 60)
        print("✅ INGESTION COMPLETE!")
        print("=" * 60)
        print(f"📊 Summary:")
        print(f"   - Documents processed: {len(documents)}")
        print(f"   - Chunks created: {len(chunks)}")
        print(f"   - Vector store: {self.persist_directory}")
        print("\n💡 You can now run queries against this knowledge base!")

if __name__ == "__main__":
    ingestion = DocumentIngestion()
    ingestion.run_ingestion()
