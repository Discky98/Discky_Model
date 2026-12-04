# Discky — Document-Trained Strict AI Workspace

Discky is a closed-domain AI assistant built with a modular frontend (`frontend/`) and a Python document-training and QA backend (`app/`). It strictly answers questions grounded in the documents you train it on—and refuses out-of-scope questions.

## Project Structure

- `frontend/` — Separated HTML, CSS, and JavaScript modules:
  - `frontend/index.html` — Workspace UI
  - `frontend/css/styles.css` — Custom dark theme, keycap, and mascot styles
  - `frontend/js/tailwind-config.js` — Tailwind theme configuration
  - `frontend/js/tech-web.js` — Interactive neural mesh background canvas
  - `frontend/js/mascot.js` — Cursor-tracking mascot & Web Speech synthesis
  - `frontend/js/engine.js` — API client for the Python backend (with static fallback)
  - `frontend/js/app.js` — Session state, document upload, and UI controllers
- `app/` — Python training and inference engine:
  - `app/config.py` — Paths, environment variables, and chunking settings
  - `app/document_loader.py` — Text extraction for `.pdf`, `.txt`, `.md`, `.json`, `.csv`
  - `app/trainer.py` — Overlapping chunker, BM25/TF-IDF trainer, and optional Gemini embeddings
  - `app/gemini_client.py` — Google Gemini REST API client (`gemini-2.5-flash`, `text-embedding-004`)
  - `app/qa_engine.py` — Strict closed-domain QA engine with refusal guardrails
  - `app/server.py` — FastAPI server serving the UI and `/api/*` routes
- `train.py` — CLI script to train Discky on your documents
- `run.py` — Launcher script for the web workspace
- `data/docs/` — Folder for documents to train via CLI

## Quick Start

1. **Install dependencies** (if not already installed):
   ```bash
   pip install -r requirements.txt
   ```

2. **(Optional) Configure Gemini API**:
   Copy `.env.example` to `.env` and add your `GEMINI_API_KEY`:
   ```bash
   cp .env.example .env
   ```
   Discky works **both** offline with its Python BM25/TF-IDF local model and online with Gemini API synthesis + embeddings.

3. **Run the workspace**:
   ```bash
   python run.py
   ```
   Then open `http://127.0.0.1:8000` in your browser and click **Train Document** to upload your `.pdf`, `.txt`, `.md`, `.json`, or `.csv` file.

4. **Or train directly from the terminal**:
   ```bash
   python train.py --files path/to/your_document.pdf --topic "My Document" --ask "What is this document about?"
   ```

## Running Tests

```bash
pytest -v
```
