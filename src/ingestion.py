"""Document ingestion and chunking module."""

import os
from pathlib import Path
from typing import List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain.schema import Document
from pydantic_settings import BaseSettings


class IngestionSettings(BaseSettings):
    """Configuration for document ingestion."""
    
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    class Config:
        env_prefix = ""
        extra = "ignore"


class DocumentIngester:
    """Handles document loading and chunking for RAG pipeline."""
    
    SUPPORTED_EXTENSIONS = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".docx": Docx2txtLoader,
    }
    
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        settings = IngestionSettings()
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
    
    def load_document(self, file_path: str) -> List[Document]:
        """Load a single document from file path."""
        path = Path(file_path)
        
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        extension = path.suffix.lower()
        
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {extension}. "
                f"Supported: {list(self.SUPPORTED_EXTENSIONS.keys())}"
            )
        
        loader_class = self.SUPPORTED_EXTENSIONS[extension]
        loader = loader_class(str(path))
        
        return loader.load()
    
    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks for embedding."""
        return self.text_splitter.split_documents(documents)
    
    def ingest(self, file_path: str) -> List[Document]:
        """Load and chunk a document in one step."""
        documents = self.load_document(file_path)
        chunks = self.chunk_documents(documents)
        
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["source_file"] = Path(file_path).name
        
        return chunks
    
    def ingest_directory(self, directory_path: str) -> List[Document]:
        """Ingest all supported documents from a directory."""
        all_chunks = []
        directory = Path(directory_path)
        
        if not directory.is_dir():
            raise NotADirectoryError(f"Not a directory: {directory_path}")
        
        for extension in self.SUPPORTED_EXTENSIONS:
            for file_path in directory.glob(f"*{extension}"):
                try:
                    chunks = self.ingest(str(file_path))
                    all_chunks.extend(chunks)
                except Exception as e:
                    print(f"Warning: Failed to process {file_path}: {e}")
        
        return all_chunks


if __name__ == "__main__":
    ingester = DocumentIngester()
    print(f"Chunk size: {ingester.chunk_size}")
    print(f"Chunk overlap: {ingester.chunk_overlap}")
    print(f"Supported formats: {list(ingester.SUPPORTED_EXTENSIONS.keys())}")
