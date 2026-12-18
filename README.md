# Agentic Research Assistant

A modular, locally runnable multi-agent research assistant powered by **FastAPI**, **Streamlit**, **LangChain**, **LangGraph**, **Groq (Qwen)**, **Google Gemini**, **PostgreSQL**, and **Qdrant** (with optional local **FAISS**).

## Architecture

```
User Query / Pasted Text / Uploaded PDF
                 │
                 ▼
      ┌────────────────────┐
      │   Memory Reader    │  ← Loads user long-term memory (LangGraph PostgresStore)
      └─────────┬──────────┘
                ▼
      ┌────────────────────┐
      │Central Orchestrator│◄───────────────────────────────────┐
      └─────────┬──────────┘                                    │
                │                                               │
   ┌────────────┼────────────┬──────────────┬─────────────┐     │
   ▼            ▼            ▼              ▼             ▼     │
Planner ──► Researcher ──► Analyst ──► Summarizer ──► Judge ────┘
(Groq)     (Parallel Send) (Groq)       (Gemini)     (Gemini)
            web | rag |
            arxiv | wikipedia
```

- **Working Memory**: LangGraph `ResearchGraphState`
- **Workflow Checkpointing**: PostgreSQL (`PostgresSaver`)
- **Long-Term User Memory**: LangGraph Store (`PostgresStore`)
- **Vector Store**: Qdrant (`BAAI/bge-base-en-v1.5` embeddings) + optional `FaissVectorStore`
- **Document Processing**: PyMuPDF (`pymupdf`) extraction, configurable `MAX_DOCUMENT_TOKENS` check, and recursive chunking

## Project Structure

```
.
├── app/
│   ├── main.py                      # FastAPI application factory (/health + /api/v1)
│   ├── core/                        # Settings, logging, custom exceptions
│   ├── api/                         # FastAPI routes, dependencies, middleware
│   ├── schemas/                     # Pydantic request, response, agent, document, tool schemas
│   ├── models/                      # SQLAlchemy ORM models & domain views
│   ├── repositories/                # PostgreSQL CRUD repositories
│   ├── integrations/
│   │   ├── llm/                     # Separate per-role LLM factories
│   │   ├── database/                # PostgreSQL engine + LangGraph checkpointer/store
│   │   └── vector_store/            # Qdrant + SentenceTransformer embeddings + optional FAISS
│   ├── tools/                       # LangChain tools (web_search, rag_search, arxiv_search, wikipedia_search)
│   ├── agents/                      # LangGraph state, prompts, nodes, edges, graph, registry
│   ├── services/                    # DocumentService, PDF processor, AgentService
│   ├── evaluation/                  # Judge evaluator, retrieval/grounding benchmarks, datasets
│   └── frontend/                    # Streamlit UI & FastAPI HTTP client
├── tests/
│   ├── unit/
│   ├── integration/
│   └── evaluation/
├── docker-compose.yml               # Local PostgreSQL + Qdrant
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Local Setup

1. **Start PostgreSQL and Qdrant**
   ```bash
   docker compose up -d
   ```

2. **Configure Python environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   cp .env.example .env
   # Add GROQ_API_KEY, GOOGLE_API_KEY, and TAVILY_API_KEY to .env
   ```

3. **Run FastAPI backend**
   ```bash
   uvicorn app.main:app --reload --port 8000
   ```

4. **Run Streamlit frontend**
   ```bash
   streamlit run app/frontend/streamlit_app.py
   ```

## Running Tests

```bash
pytest -v
```
