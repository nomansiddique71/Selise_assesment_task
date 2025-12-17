# Mini Agentic RAG System

Domain Knowledge QA with Agentic Behavior - Answers questions from your documents with minimal hallucinations.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Azure OpenAI

Create `.env` file with your credentials:
```env
AZURE_OPENAI_ENDPOINT=your-endpoint
AZURE_OPENAI_API_KEY=your-api-key
AZURE_OPENAI_DEPLOYMENT_NAME=your-deployment-name
AZURE_OPENAI_API_VERSION=2025-01-01-preview

AZURE_EMBEDDING_ENDPOINT=your-endpoint
AZURE_EMBEDDING_API_KEY=your-api-key
AZURE_EMBEDDING_DEPLOYMENT_NAME=text-embedding-ada-002
AZURE_EMBEDDING_API_VERSION=2023-05-15
```

### 3. Add Documents

Place your PDFs or TXT files in the `documents/` folder.

### 4. Run

```bash
streamlit run app.py
```

Open browser at `http://localhost:8501`

## Features

✅ **RAG Pipeline** - Document chunking, embeddings, vector search  
✅ **Agentic Behavior** - Tool calling, self-reflection, answer generation  
✅ **Custom Vector Store** - Fast similarity search with NumPy  
✅ **Chat Interface** - Interactive Streamlit UI  
✅ **Minimal Hallucinations** - Retrieval-based grounding  

## Usage

1. **Chat Mode** - Conversational interface
2. **Single Query** - One-time questions
3. **Adjust Settings** - Toggle self-reflection, change top-K documents
4. **Rebuild** - Click "Rebuild Vector Store" after adding new documents

## Architecture

```
Documents → Chunking → Embeddings → Vector Store
                                        ↓
User Query → Retrieval → Agent (Tool Calling + Self-Reflection) → Answer
```

## Requirements

- Python 3.9+
- Azure OpenAI account with chat and embedding deployments
- 2-50 PDF/TXT documents recommended

---

**Assessment:** Build a Mini Agentic RAG System for Domain Knowledge QA
