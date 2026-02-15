"""
Query and Retrieval System
Searches vector store and generates answers with citations
"""

import os
from typing import List, Dict

# CORRECTED IMPORTS for langchain 1.2+
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from dotenv import load_dotenv

load_dotenv()

class DocumentRetrieval:
    def __init__(self, persist_directory: str = "data/chromadb"):
        self.persist_directory = persist_directory
        
        # Initialize embeddings (same as ingestion)
        self.embeddings = OpenAIEmbeddings(
            model="text-embedding-ada-002",
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Load vector store
        self.vector_store = Chroma(
            persist_directory=persist_directory,
            embedding_function=self.embeddings
        )
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model="gpt-4",  # or "gpt-3.5-turbo" for cheaper
            temperature=0,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Create retriever
        self.retriever = self.vector_store.as_retriever(
            search_kwargs={"k": 5}  # Return top 5 chunks
        )
        
        # Create prompt template (new API)
        self.prompt = ChatPromptTemplate.from_template(
            """Use the following pieces of context to answer the question at the end. 
If you don't know the answer, just say that you don't know, don't try to make up an answer.
Always cite which document/page the information came from.

Context: {context}

Question: {question}

Answer with citations:"""
        )
        
        # Create RAG chain using LCEL (LangChain Expression Language)
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        
        self.rag_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
    
    def query(self, question: str) -> Dict:
        """Query the knowledge base"""
        print(f"\n❓ Question: {question}")
        print("🔍 Searching knowledge base...")
        
        try:
            # Get relevant documents (for displaying sources)
            source_docs = self.retriever.invoke(question)
            
            # Get answer from RAG chain
            answer = self.rag_chain.invoke(question)
            
            print(f"\n✅ Answer: {answer}")
            print(f"\n📚 Sources ({len(source_docs)} documents):")
            for i, doc in enumerate(source_docs, 1):
                source = doc.metadata.get('source', 'Unknown')
                page = doc.metadata.get('page', 'N/A')
                print(f"   {i}. {source} (Page {page})")
                print(f"      Preview: {doc.page_content[:100]}...")
            
            return {
                'question': question,
                'answer': answer,
                'sources': source_docs
            }
            
        except Exception as e:
            print(f"❌ Error during query: {e}")
            return {
                'question': question,
                'answer': f"Error: {e}",
                'sources': []
            }
    
    def similarity_search(self, query: str, k: int = 5) -> List:
        """Simple similarity search without LLM"""
        print(f"\n🔍 Similarity search for: {query}")
        
        results = self.vector_store.similarity_search(query, k=k)
        
        print(f"✅ Found {len(results)} relevant documents:")
        for i, doc in enumerate(results, 1):
            print(f"\n{i}. Source: {doc.metadata.get('source', 'Unknown')}")
            print(f"   Content: {doc.page_content[:200]}...")
        
        return results

def main():
    """Test retrieval system"""
    print("=" * 60)
    print("🔍 RAG QUERY SYSTEM - INTERACTIVE MODE")
    print("=" * 60)
    
    retrieval = DocumentRetrieval()
    
    print("\n💡 Loaded knowledge base. Ask me anything!")
    print("   Type 'quit' to exit\n")
    
    while True:
        question = input("❓ Your question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("\n👋 Goodbye!")
            break
            
        if not question:
            continue
            
        retrieval.query(question)
        print("\n" + "-" * 60 + "\n")

if __name__ == "__main__":
    main()
