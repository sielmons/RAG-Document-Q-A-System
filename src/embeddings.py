"""Vector store management module."""

import os
from pathlib import Path
from typing import List, Optional

from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from pydantic_settings import BaseSettings


class EmbeddingSettings(BaseSettings):
    """Configuration for embeddings and vector store."""
    
    openai_api_key: Optional[str] = None
    embedding_model: str = "text-embedding-3-small"
    chroma_persist_dir: str = "./chroma_db"
    
    class Config:
        env_prefix = ""
        extra = "ignore"


class VectorStoreManager:
    """Manages vector store operations for RAG pipeline."""
    
    def __init__(
        self,
        persist_directory: Optional[str] = None,
        embedding_model: Optional[str] = None,
        collection_name: str = "documents",
    ):
        settings = EmbeddingSettings()
        
        self.persist_directory = persist_directory or settings.chroma_persist_dir
        self.collection_name = collection_name
        
        self.embeddings = OpenAIEmbeddings(
            model=embedding_model or settings.embedding_model,
            openai_api_key=settings.openai_api_key,
        )
        
        self._vectorstore: Optional[Chroma] = None
    
    @property
    def vectorstore(self) -> Chroma:
        """Get or create the vector store."""
        if self._vectorstore is None:
            persist_path = Path(self.persist_directory)
            
            if persist_path.exists() and any(persist_path.iterdir()):
                self._vectorstore = Chroma(
                    persist_directory=str(persist_path),
                    embedding_function=self.embeddings,
                    collection_name=self.collection_name,
                )
            else:
                persist_path.mkdir(parents=True, exist_ok=True)
                self._vectorstore = Chroma(
                    persist_directory=str(persist_path),
                    embedding_function=self.embeddings,
                    collection_name=self.collection_name,
                )
        
        return self._vectorstore
    
    def add_documents(self, documents: List[Document]) -> List[str]:
        """Add documents to the vector store."""
        if not documents:
            return []
        
        ids = self.vectorstore.add_documents(documents)
        return ids
    
    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
    ) -> List[Document]:
        """Search for similar documents."""
        return self.vectorstore.similarity_search(
            query=query,
            k=k,
            filter=filter,
        )
    
    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
    ) -> List[tuple[Document, float]]:
        """Search with relevance scores."""
        return self.vectorstore.similarity_search_with_score(
            query=query,
            k=k,
            filter=filter,
        )
    
    def get_retriever(self, search_kwargs: Optional[dict] = None):
        """Get a retriever for use in chains."""
        search_kwargs = search_kwargs or {"k": 4}
        return self.vectorstore.as_retriever(search_kwargs=search_kwargs)
    
    def delete_collection(self):
        """Delete the entire collection."""
        self.vectorstore.delete_collection()
        self._vectorstore = None
    
    def get_document_count(self) -> int:
        """Get the number of documents in the store."""
        return self.vectorstore._collection.count()


if __name__ == "__main__":
    manager = VectorStoreManager()
    print(f"Persist directory: {manager.persist_directory}")
    print(f"Collection name: {manager.collection_name}")
