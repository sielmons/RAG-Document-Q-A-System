"""FastAPI REST API for RAG Document Q&A."""

import os
import tempfile
from typing import List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .ingestion import DocumentIngester
from .embeddings import VectorStoreManager
from .retrieval import RAGChain


ingester: Optional[DocumentIngester] = None
vector_store: Optional[VectorStoreManager] = None
rag_chain: Optional[RAGChain] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global ingester, vector_store, rag_chain
    ingester = DocumentIngester()
    vector_store = VectorStoreManager()
    rag_chain = RAGChain(vector_store_manager=vector_store)
    yield
    pass


app = FastAPI(
    title="RAG Document Q&A API",
    description="Upload documents and ask questions using RAG",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class QueryRequest(BaseModel):
    question: str
    include_sources: bool = False


class QueryResponse(BaseModel):
    answer: str
    sources: Optional[List[dict]] = None


class UploadResponse(BaseModel):
    message: str
    filename: str
    chunks_added: int


class HealthResponse(BaseModel):
    status: str
    document_count: int


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API health and document count."""
    try:
        count = vector_store.get_document_count() if vector_store else 0
        return HealthResponse(status="healthy", document_count=count)
    except Exception:
        return HealthResponse(status="healthy", document_count=0)


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload a document for indexing."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")
    
    extension = os.path.splitext(file.filename)[1].lower()
    if extension not in ingester.SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Supported: {list(ingester.SUPPORTED_EXTENSIONS.keys())}",
        )
    
    with tempfile.NamedTemporaryFile(delete=False, suffix=extension) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name
    
    try:
        chunks = ingester.ingest(tmp_path)
        for chunk in chunks:
            chunk.metadata["original_filename"] = file.filename
        
        vector_store.add_documents(chunks)
        
        return UploadResponse(
            message="Document uploaded and indexed successfully",
            filename=file.filename,
            chunks_added=len(chunks),
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(tmp_path)


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """Ask a question about uploaded documents."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        if request.include_sources:
            result = rag_chain.query_with_sources(request.question)
            return QueryResponse(
                answer=result["answer"],
                sources=result["sources"],
            )
        else:
            answer = rag_chain.query(request.question)
            return QueryResponse(answer=answer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/stream")
async def query_stream(request: QueryRequest):
    """Stream the answer token by token."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    async def generate():
        async for token in rag_chain.astream(request.question):
            yield token
    
    return StreamingResponse(generate(), media_type="text/plain")


@app.delete("/documents")
async def clear_documents():
    """Clear all documents from the vector store."""
    try:
        vector_store.delete_collection()
        return {"message": "All documents cleared successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
