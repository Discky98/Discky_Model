# Discky — Document-Trained Strict AI Workspace

Discky is a closed-domain conversational AI assistant built on a full Python stack:

- **Backend**: Python + FastAPI (`app/server.py`)
- **AI Engine**: Google Gemini API (`gemini-2.5-flash`) with local BM25 fallback (`app/gemini_client.py`, `app/qa_engine.py`)
- **Embeddings**: Gemini embedding model (`text-embedding-004`)
- **Vector Database**: ChromaDB (`app/vector_store.py`, stored in `data/chroma_db/`)
- **Main Database**: PostgreSQL (Neon) via SQLAlchemy 2.0 (`app/database.py`, with SQLite fallback when `DATABASE_URL` is unset)
- **Document Processing**: PyMuPDF (`.pdf`), `python-docx` (`.docx`), plus `.txt`, `.md`, `.json`, `.csv` (`app/document_loader.py`)

## Setup & Migration to Neon PostgreSQL + ChromaDB

1. **Install all dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure `.env`**:
   Copy `.env.example` to `.env` and fill in your credentials:
   ```env
   GEMINI_API_KEY=your_google_gemini_api_key
   DATABASE_URL=postgresql://USER:PASSWORD@ep-xxx.aws.neon.tech/neondb?sslmode=require
   ```

3. **Run the database & vector migration**:
   ```bash
   python migrate.py
   ```
   This creates all PostgreSQL tables on Neon (`topic_settings`, `documents`, `document_chunks`, `chat_sessions`, `chat_messages`), migrates your trained documents, and populates ChromaDB with Gemini embeddings.

4. **Start the workspace**:
   ```bash
   python run.py
   ```
   Open `http://127.0.0.1:8000` in your browser.

5. **Train via CLI (optional)**:
   ```bash
   python train.py --files data/docs/artificial_intelligence_guide.txt --topic "Artificial Intelligence Guide" --embeddings
   ```

## Running Tests

```bash
pytest -v
```
