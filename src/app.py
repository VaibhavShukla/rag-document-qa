"""
Streamlit Web UI for RAG System
"""

import streamlit as st
import os
from pathlib import Path
from retrieval import DocumentRetrieval
from ingestion import DocumentIngestion

# Page config
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📚",
    layout="wide"
)

# Initialize session state
if 'retrieval' not in st.session_state:
    if os.path.exists("data/chromadb"):
        st.session_state.retrieval = DocumentRetrieval()
    else:
        st.session_state.retrieval = None

if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Title
st.title("📚 RAG Document Q&A System")
st.markdown("Ask questions about your documents and get answers with citations!")

# Sidebar
with st.sidebar:
    st.header("📁 Document Management")
    
    # Check if vector store exists
    if os.path.exists("data/chromadb"):
        st.success("✅ Knowledge base loaded")
        
        # Show document stats
        docs_path = Path("documents")
        pdf_count = len(list(docs_path.glob("*.pdf")))
        st.metric("Documents", pdf_count)
        
        # Re-index button
        if st.button("🔄 Re-index Documents"):
            with st.spinner("Re-indexing documents..."):
                ingestion = DocumentIngestion()
                ingestion.run_ingestion()
                st.session_state.retrieval = DocumentRetrieval()
                st.success("✅ Re-indexing complete!")
                st.rerun()
    else:
        st.warning("⚠️ No knowledge base found")
        st.info("Add PDF files to 'documents/' folder and click below:")
        
        if st.button("🚀 Index Documents"):
            with st.spinner("Indexing documents..."):
                ingestion = DocumentIngestion()
                ingestion.run_ingestion()
                st.session_state.retrieval = DocumentRetrieval()
                st.success("✅ Indexing complete!")
                st.rerun()
    
    st.divider()
    
    # Settings
    st.header("⚙️ Settings")
    temperature = st.slider("Temperature", 0.0, 1.0, 0.0, 0.1)
    top_k = st.slider("Results to retrieve", 1, 10, 5)
    
    st.divider()
    
    # Clear chat
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Main content
if st.session_state.retrieval is None:
    st.info("👈 Please index your documents first using the sidebar")
else:
    # Chat interface
    st.subheader("💬 Ask Questions")
    
    # Display chat history
    for chat in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(chat['question'])
        
        with st.chat_message("assistant"):
            st.write(chat['answer'])
            
            if chat['sources']:
                with st.expander("📚 View Sources"):
                    for j, source in enumerate(chat['sources'], 1):
                        st.markdown(f"**Source {j}:** {source.metadata.get('source', 'Unknown')} (Page {source.metadata.get('page', 'N/A')})")
                        st.text(source.page_content[:300] + "...")
                        st.divider()
    
    # Input
    question = st.chat_input("Ask a question about your documents...")
    
    if question:
        # Add user message
        with st.chat_message("user"):
            st.write(question)
        
        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.retrieval.query(question)
                
                st.write(result['answer'])
                
                if result['sources']:
                    with st.expander("📚 View Sources"):
                        for i, source in enumerate(result['sources'], 1):
                            st.markdown(f"**Source {i}:** {source.metadata.get('source', 'Unknown')} (Page {source.metadata.get('page', 'N/A')})")
                            st.text(source.page_content[:300] + "...")
                            st.divider()
        
        # Save to history
        st.session_state.chat_history.append({
            'question': question,
            'answer': result['answer'],
            'sources': result['sources']
        })
        
        st.rerun()

# Footer
st.divider()
st.markdown("""
<div style='text-align: center; color: gray;'>
    Built with LangChain, OpenAI, ChromaDB, and Streamlit
</div>
""", unsafe_allow_html=True)
