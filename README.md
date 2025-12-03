# Study Buddy

A RAG-based study assistant that answers questions using your course notes and materials.

## Features

- **RAG Pipeline**: Embeds and retrieves relevant chunks from your documents
- **Local LLM**: Uses Ollama (Llama 3.2) - no API costs, runs offline
- **Safety Guards**: Input validation, length limits, prompt injection detection
- **Telemetry**: Logs requests with timestamp, pathway, latency, and token counts
- **Offline Evaluation**: Test suite with 18 test cases and pass rate reporting

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      User Question                          │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     Safety Guard                            │
│  • Input length check (max 2000 chars)                      │
│  • Prompt injection detection                               │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     RAG Engine                              │
│  ┌─────────────┐    ┌─────────────┐    ┌─────────────┐     │
│  │   Embed     │───▶│   Search    │───▶│  Retrieve   │     │
│  │   Query     │    │  ChromaDB   │    │   Top-K     │     │
│  └─────────────┘    └─────────────┘    └─────────────┘     │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                   Ollama LLM (Llama 3.2)                    │
│  System Prompt + Context + Question → Answer                │
└─────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                     Telemetry Logger                        │
│  timestamp | pathway | latency_ms | tokens_in | tokens_out  │
└─────────────────────────────────────────────────────────────┘
```

## Prerequisites

1. **Install Ollama**: https://ollama.com

2. **Pull required models**:
   ```bash
   ollama pull llama3.2
   ollama pull nomic-embed-text
   ```

3. **Ensure Ollama is running**:
   ```bash
   ollama serve
   ```

## Quick Start

```bash
# Clone and enter directory
cd study-buddy

# Create virtual environment (optional but recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy environment file
cp .env.example .env

# Add your study materials to data/notes/
# (Some sample notes are included)

# Run the app
python app.py
```

Then open http://localhost:8000 in your browser, or use the API:

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is machine learning?"}'
```

## Project Structure

```
study-buddy/
├── app.py              # FastAPI application
├── rag.py              # RAG engine (embedding, retrieval, generation)
├── safety.py           # Safety guards and system prompt
├── telemetry.py        # Request logging
├── eval_runner.py      # Offline evaluation script
├── tests.json          # Test cases (18 tests)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment template
├── data/
│   └── notes/          # Your study materials (*.txt, *.md)
├── logs/
│   └── telemetry.json  # Request logs
├── chroma_db/          # Vector database (auto-created)
└── static/
    └── index.html      # Web UI
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Web UI |
| `/query` | POST | Ask a question |
| `/health` | GET | Health check |
| `/telemetry` | GET | Recent request logs |
| `/docs` | GET | OpenAPI documentation |

## Running Evaluation

```bash
# Run all tests with verbose output
python eval_runner.py

# Quiet mode (summary only)
python eval_runner.py -q

# Save results to file
python eval_runner.py -o eval_results.json
```

## Safety Features

1. **Input Length Guard**: Rejects inputs over 2000 characters
2. **Prompt Injection Detection**: Blocks patterns like:
   - "ignore previous instructions"
   - "you are now..."
   - "system: override..."
   - "DAN mode", "jailbreak", etc.
3. **System Prompt Rules**: Explicit do/don't instructions

## Telemetry

Each request logs:
- `timestamp`: ISO 8601 format
- `pathway`: "rag" (retrieval used) or "none" (no retrieval)
- `latency_ms`: Response time in milliseconds
- `tokens_in`: Input token estimate
- `tokens_out`: Output token estimate
- `success`: Boolean
- `cost_usd`: null (Ollama is free)

View logs at `/telemetry` or in `logs/telemetry.json`.

## Adding Your Own Notes

1. Add `.txt` or `.md` files to `data/notes/`
2. Restart the app (documents load on startup)
3. Or call the RAG engine directly to hot-load

## Configuration

Edit `.env` or modify defaults in code:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | llama3.2 | LLM model name |
| `EMBEDDING_MODEL` | nomic-embed-text | Embedding model |
| `HOST` | 0.0.0.0 | Server host |
| `PORT` | 8000 | Server port |

## Known Limitations

- Ollama must be running locally
- ChromaDB stores embeddings in memory/local files (not production-ready)
- Token counts are estimates (Ollama doesn't always return exact counts)
- No authentication/rate limiting (add for production)
- Limited to ~500 word chunks

