"""Streamlit UI for RAG Document Q&A."""

import os
import sys
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ingestion import DocumentIngester
from src.embeddings import VectorStoreManager
from src.retrieval import RAGChain


st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource
def get_components():
    """Initialize and cache RAG components."""
    ingester = DocumentIngester()
    vector_store = VectorStoreManager()
    rag_chain = RAGChain(vector_store_manager=vector_store)
    return ingester, vector_store, rag_chain


def main():
    st.title("📚 RAG Document Q&A")
    st.markdown("Upload documents and ask questions using AI-powered retrieval.")
    
    ingester, vector_store, rag_chain = get_components()
    
    with st.sidebar:
        st.header("📤 Upload Documents")
        
        uploaded_files = st.file_uploader(
            "Choose files",
            type=["pdf", "txt", "docx"],
            accept_multiple_files=True,
            help="Supported formats: PDF, TXT, DOCX",
        )
        
        if uploaded_files:
            if st.button("🔄 Process Documents", type="primary"):
                with st.spinner("Processing documents..."):
                    total_chunks = 0
                    
                    for uploaded_file in uploaded_files:
                        extension = os.path.splitext(uploaded_file.name)[1].lower()
                        
                        with tempfile.NamedTemporaryFile(
                            delete=False, suffix=extension
                        ) as tmp:
                            tmp.write(uploaded_file.getvalue())
                            tmp_path = tmp.name
                        
                        try:
                            chunks = ingester.ingest(tmp_path)
                            for chunk in chunks:
                                chunk.metadata["original_filename"] = uploaded_file.name
                            
                            vector_store.add_documents(chunks)
                            total_chunks += len(chunks)
                            st.success(f"✅ {uploaded_file.name}: {len(chunks)} chunks")
                        except Exception as e:
                            st.error(f"❌ {uploaded_file.name}: {str(e)}")
                        finally:
                            os.unlink(tmp_path)
                    
                    if total_chunks > 0:
                        st.success(f"🎉 Total: {total_chunks} chunks indexed")
        
        st.divider()
        
        try:
            doc_count = vector_store.get_document_count()
            st.metric("📊 Indexed Chunks", doc_count)
        except Exception:
            st.metric("📊 Indexed Chunks", 0)
        
        if st.button("🗑️ Clear All Documents"):
            try:
                vector_store.delete_collection()
                st.cache_resource.clear()
                st.success("All documents cleared!")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    st.header("💬 Ask Questions")
    
    if "messages" not in st.session_state:
        st.session_state.messages = []
    
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if "sources" in message:
                with st.expander("📎 Sources"):
                    for source in message["sources"]:
                        st.markdown(f"**{source['source']}** (chunk {source['chunk_id']})")
                        st.text(source["content"])
    
    if question := st.chat_input("Ask a question about your documents..."):
        st.session_state.messages.append({"role": "user", "content": question})
        
        with st.chat_message("user"):
            st.markdown(question)
        
        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    result = rag_chain.query_with_sources(question)
                
                st.markdown(result["answer"])
                
                if result["sources"]:
                    with st.expander("📎 Sources"):
                        for source in result["sources"]:
                            st.markdown(
                                f"**{source['source']}** (chunk {source['chunk_id']})"
                            )
                            st.text(source["content"])
                
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "sources": result["sources"],
                })
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg,
                })


if __name__ == "__main__":
    main()
