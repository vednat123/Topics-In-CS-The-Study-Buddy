"""
Study Buddy - RAG-based Study Assistant
Main FastAPI application
"""

import os
import time
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from rag import RAGEngine
from safety import SafetyGuard, SYSTEM_PROMPT
from telemetry import TelemetryLogger

load_dotenv()

app = FastAPI(title="Study Buddy", description="RAG-based Study Assistant")

# Mount static files
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

# Initialize components
rag_engine = RAGEngine()
safety_guard = SafetyGuard()
telemetry = TelemetryLogger()


class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    pathway: str


@app.on_event("startup")
async def startup_event():
    """Load documents into RAG engine on startup."""
    data_dir = os.path.join(os.path.dirname(__file__), "data", "notes")
    if os.path.exists(data_dir):
        rag_engine.load_documents(data_dir)
        print(f"Loaded documents from {data_dir}")
    else:
        print(f"Warning: Data directory {data_dir} not found")


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the main UI."""
    html_path = os.path.join(os.path.dirname(__file__), "static", "index.html")
    if os.path.exists(html_path):
        with open(html_path, "r", encoding="utf-8") as f:
            html = f.read()
        return HTMLResponse(content=html)
    return HTMLResponse(
        content="""
        <html>
            <head><title>Study Buddy</title></head>
            <body>
                <h1>Study Buddy API</h1>
                <p>POST to /query with {"question": "your question"}</p>
                <p>See /docs for API documentation</p>
            </body>
        </html>
        """,
        status_code=200,
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Process a study question using RAG."""
    start_time = time.time()
    pathway = "none"
    
    # Safety check: input length
    length_check = safety_guard.check_input_length(request.question)
    if not length_check["safe"]:
        telemetry.log(
            pathway="blocked",
            latency_ms=0,
            tokens_in=0,
            tokens_out=0,
            success=False,
            error="input_too_long"
        )
        raise HTTPException(status_code=400, detail=length_check["message"])
    
    # Safety check: prompt injection
    injection_check = safety_guard.check_prompt_injection(request.question)
    if not injection_check["safe"]:
        telemetry.log(
            pathway="blocked",
            latency_ms=0,
            tokens_in=0,
            tokens_out=0,
            success=False,
            error="prompt_injection"
        )
        raise HTTPException(status_code=400, detail=injection_check["message"])
    
    try:
        # Retrieve relevant context
        retrieval_results = rag_engine.retrieve(request.question, top_k=3)
        
        if retrieval_results["chunks"]:
            pathway = "rag"
            context = "\n\n---\n\n".join(retrieval_results["chunks"])
            sources = retrieval_results["sources"]
        else:
            pathway = "none"
            context = "No relevant documents found in the knowledge base."
            sources = []
        
        # Generate response using Ollama
        answer, token_info = rag_engine.generate_response(
            question=request.question,
            context=context,
            system_prompt=SYSTEM_PROMPT
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Log telemetry
        telemetry.log(
            pathway=pathway,
            latency_ms=latency_ms,
            tokens_in=token_info.get("prompt_tokens", 0),
            tokens_out=token_info.get("completion_tokens", 0),
            success=True
        )
        
        return QueryResponse(
            answer=answer,
            sources=sources,
            pathway=pathway
        )
        
    except Exception as e:
        latency_ms = (time.time() - start_time) * 1000
        telemetry.log(
            pathway=pathway,
            latency_ms=latency_ms,
            tokens_in=0,
            tokens_out=0,
            success=False,
            error=str(e)
        )
        raise HTTPException(status_code=500, detail=f"Error processing query: {str(e)}")


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy", "documents_loaded": rag_engine.document_count}


@app.get("/telemetry")
async def get_telemetry():
    """Get recent telemetry data."""
    return telemetry.get_recent(limit=50)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
