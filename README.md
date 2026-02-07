# 📚 RAG Document Q&A System

A production-ready Retrieval-Augmented Generation (RAG) system for intelligent document querying. Upload PDFs or text documents and ask questions in natural language.

![RAG Architecture](https://miro.medium.com/v2/resize:fit:1400/1*H6hR6-V8b5aNFXr4dPxYTg.png)

## 🚀 Features

- **Multi-format Support**: PDF, TXT, DOCX documents
- **Intelligent Chunking**: Smart text splitting with overlap for context preservation
- **Vector Search**: ChromaDB for efficient similarity search
- **Streaming Responses**: Real-time answer generation
- **REST API**: FastAPI backend for integration
- **Interactive UI**: Streamlit demo interface
- **Docker Ready**: One-command deployment

## 🏗️ Architecture

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Upload    │────▶│  Chunking   │────▶│  Embedding  │
│  Documents  │     │  & Parsing  │     │  Generation │
└─────────────┘     └─────────────┘     └──────┬──────┘
                                               │
                                               ▼
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Answer    │◀────│     LLM     │◀────│   Vector    │
│  Response   │     │  Generation │     │   Store     │
└─────────────┘     └─────────────┘     └─────────────┘
```

## 🛠️ Tech Stack

- **LangChain**: RAG orchestration
- **OpenAI/Claude**: LLM for answer generation
- **ChromaDB**: Vector database
- **FastAPI**: REST API framework
- **Streamlit**: Interactive UI
- **Docker**: Containerization

## 📦 Installation

### Local Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/rag-document-qa.git
cd rag-document-qa

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env with your API keys
```

### Docker Setup

```bash
docker-compose up --build
```

## 🚀 Quick Start

### 1. Start the API Server

```bash
uvicorn src.api:app --reload --port 8000
```

### 2. Launch Streamlit UI

```bash
streamlit run streamlit_app.py
```

### 3. Access the Application

- **Streamlit UI**: http://localhost:8501
- **API Docs**: http://localhost:8000/docs

## 📖 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/upload` | POST | Upload documents for indexing |
| `/query` | POST | Ask questions about documents |
| `/health` | GET | Health check |

## 🔧 Configuration

Edit `.env` file:

```env
OPENAI_API_KEY=your_openai_key
# OR
ANTHROPIC_API_KEY=your_anthropic_key

CHUNK_SIZE=1000
CHUNK_OVERLAP=200
EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o-mini
```

## 📁 Project Structure

```
rag-document-qa/
├── src/
│   ├── __init__.py
│   ├── ingestion.py    # Document loading & chunking
│   ├── embeddings.py   # Vector store operations
│   ├── retrieval.py    # RAG chain logic
│   └── api.py          # FastAPI endpoints
├── streamlit_app.py    # Interactive demo UI
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
├── .env.example
└── README.md
```

## 👨‍💻 Author

**Monsif Amini**  
AI Engineer | Data Scientist

## 📄 License

MIT License
