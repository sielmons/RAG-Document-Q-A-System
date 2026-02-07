"""RAG chain module for question answering."""

from typing import Optional, AsyncIterator

from langchain.prompts import ChatPromptTemplate
from langchain.schema import Document
from langchain.schema.runnable import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from pydantic_settings import BaseSettings

from .embeddings import VectorStoreManager


class RetrievalSettings(BaseSettings):
    """Configuration for RAG retrieval."""
    
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    llm_model: str = "gpt-4o-mini"
    
    class Config:
        env_prefix = ""
        extra = "ignore"


RAG_PROMPT_TEMPLATE = """You are a helpful AI assistant that answers questions based on the provided context.

Context:
{context}

Question: {question}

Instructions:
- Answer based ONLY on the provided context
- If the context doesn't contain enough information, say so clearly
- Be concise but comprehensive
- Cite specific parts of the context when relevant

Answer:"""


class RAGChain:
    """Retrieval-Augmented Generation chain for Q&A."""
    
    def __init__(
        self,
        vector_store_manager: Optional[VectorStoreManager] = None,
        llm_model: Optional[str] = None,
        use_anthropic: bool = False,
    ):
        settings = RetrievalSettings()
        
        self.vector_store = vector_store_manager or VectorStoreManager()
        
        if use_anthropic and settings.anthropic_api_key:
            self.llm = ChatAnthropic(
                model=llm_model or "claude-3-haiku-20240307",
                anthropic_api_key=settings.anthropic_api_key,
            )
        else:
            self.llm = ChatOpenAI(
                model=llm_model or settings.llm_model,
                openai_api_key=settings.openai_api_key,
                temperature=0,
            )
        
        self.prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
        self._chain = None
    
    def _format_docs(self, docs: list[Document]) -> str:
        """Format retrieved documents for the prompt."""
        formatted = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source_file", "Unknown")
            formatted.append(f"[Source {i}: {source}]\n{doc.page_content}")
        return "\n\n---\n\n".join(formatted)
    
    @property
    def chain(self):
        """Build and return the RAG chain."""
        if self._chain is None:
            retriever = self.vector_store.get_retriever({"k": 4})
            
            self._chain = (
                {
                    "context": retriever | self._format_docs,
                    "question": RunnablePassthrough(),
                }
                | self.prompt
                | self.llm
            )
        
        return self._chain
    
    def query(self, question: str) -> str:
        """Query the RAG system with a question."""
        response = self.chain.invoke(question)
        return response.content
    
    async def aquery(self, question: str) -> str:
        """Async query the RAG system."""
        response = await self.chain.ainvoke(question)
        return response.content
    
    async def astream(self, question: str) -> AsyncIterator[str]:
        """Stream the response token by token."""
        async for chunk in self.chain.astream(question):
            if hasattr(chunk, "content"):
                yield chunk.content
    
    def query_with_sources(self, question: str) -> dict:
        """Query and return answer with source documents."""
        retriever = self.vector_store.get_retriever({"k": 4})
        docs = retriever.invoke(question)
        
        context = self._format_docs(docs)
        prompt_value = self.prompt.invoke({
            "context": context,
            "question": question,
        })
        
        response = self.llm.invoke(prompt_value)
        
        sources = [
            {
                "content": doc.page_content[:200] + "...",
                "source": doc.metadata.get("source_file", "Unknown"),
                "chunk_id": doc.metadata.get("chunk_id", -1),
            }
            for doc in docs
        ]
        
        return {
            "answer": response.content,
            "sources": sources,
        }


if __name__ == "__main__":
    print("RAG Chain module loaded successfully")
