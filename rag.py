"""
RAG Engine - Handles document loading, embedding, and retrieval
Uses Ollama for embeddings and LLM generation
Uses NumPy for vector storage (no ChromaDB dependency)
"""

import os
import json
import hashlib
import pickle
from pathlib import Path
import numpy as np
import ollama


class RAGEngine:
    def __init__(
        self,
        embedding_model: str = "nomic-embed-text",
        llm_model: str = "llama3.2",
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ):
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.document_count = 0
        
        # Storage paths
        self.storage_dir = Path(__file__).parent / "vector_store"
        self.storage_dir.mkdir(exist_ok=True)
        self.index_path = self.storage_dir / "index.pkl"
        
        # In-memory storage
        self.documents = []  # List of {"id": str, "text": str, "source": str, "embedding": list}
        
        # Load existing index if available
        self._load_index()
    
    def _load_index(self):
        """Load existing index from disk."""
        if self.index_path.exists():
            try:
                with open(self.index_path, "rb") as f:
                    self.documents = pickle.load(f)
                print(f"Loaded {len(self.documents)} chunks from index")
            except Exception as e:
                print(f"Could not load index: {e}")
                self.documents = []
    
    def _save_index(self):
        """Save index to disk."""
        with open(self.index_path, "wb") as f:
            pickle.dump(self.documents, f)
    
    def _chunk_text(self, text: str, source: str) -> list[dict]:
        """Split text into overlapping chunks."""
        chunks = []
        words = text.split()
        
        if len(words) <= self.chunk_size:
            return [{"text": text, "source": source}]
        
        start = 0
        while start < len(words):
            end = start + self.chunk_size
            chunk_words = words[start:end]
            chunk_text = " ".join(chunk_words)
            
            chunks.append({
                "text": chunk_text,
                "source": source
            })
            
            start = end - self.chunk_overlap
            if start >= len(words):
                break
        
        return chunks
    
    def _get_embedding(self, text: str) -> list[float]:
        """Get embedding vector for text using Ollama."""
        response = ollama.embeddings(
            model=self.embedding_model,
            prompt=text
        )
        return response["embedding"]
    
    def _generate_id(self, text: str, source: str) -> str:
        """Generate unique ID for a chunk."""
        content = f"{source}:{text[:100]}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _cosine_similarity(self, vec1: list, vec2: list) -> float:
        """Compute cosine similarity between two vectors."""
        a = np.array(vec1)
        b = np.array(vec2)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
    
    def load_documents(self, directory: str) -> int:
        """Load all documents from a directory."""
        loaded = 0
        directory = Path(directory)
        
        # Support multiple file types
        extensions = ["*.txt", "*.md", "*.markdown"]
        
        for ext in extensions:
            for filepath in directory.glob(ext):
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read()
                    
                    if content.strip():
                        self.add_document(content, source=filepath.name)
                        loaded += 1
                        print(f"Loaded: {filepath.name}")
                        
                except Exception as e:
                    print(f"Error loading {filepath}: {e}")
        
        self.document_count = loaded
        self._save_index()
        return loaded
    
    def add_document(self, text: str, source: str) -> int:
        """Add a document to the vector store."""
        chunks = self._chunk_text(text, source)
        added = 0
        
        # Get existing IDs
        existing_ids = {doc["id"] for doc in self.documents}
        
        for chunk in chunks:
            chunk_id = self._generate_id(chunk["text"], chunk["source"])
            
            # Skip if already exists
            if chunk_id in existing_ids:
                continue
            
            embedding = self._get_embedding(chunk["text"])
            
            self.documents.append({
                "id": chunk_id,
                "text": chunk["text"],
                "source": chunk["source"],
                "embedding": embedding
            })
            added += 1
        
        if added > 0:
            self._save_index()
        
        return added
    
    def retrieve(self, query: str, top_k: int = 3) -> dict:
        """Retrieve relevant chunks for a query."""
        if not self.documents:
            return {"chunks": [], "sources": []}
        
        query_embedding = self._get_embedding(query)
        
        # Calculate similarities
        similarities = []
        for doc in self.documents:
            sim = self._cosine_similarity(query_embedding, doc["embedding"])
            similarities.append((sim, doc))
        
        # Sort by similarity (highest first)
        similarities.sort(key=lambda x: x[0], reverse=True)
        
        # Get top-k results
        top_results = similarities[:top_k]
        
        chunks = [doc["text"] for _, doc in top_results]
        sources = list(set(doc["source"] for _, doc in top_results))
        
        return {
            "chunks": chunks,
            "sources": sources
        }
    
    def generate_response(
        self,
        question: str,
        context: str,
        system_prompt: str
    ) -> tuple[str, dict]:
        """Generate a response using Ollama LLM."""
        
        user_message = f"""Use the following context to answer the question. 
If the context doesn't contain relevant information, say so.

Context:
{context}

Question: {question}

Answer:"""
        
        response = ollama.chat(
            model=self.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message}
            ]
        )
        
        answer = response["message"]["content"]
        
        # Ollama doesn't always return token counts, estimate if needed
        token_info = {
            "prompt_tokens": response.get("prompt_eval_count", len(user_message.split()) + len(system_prompt.split())),
            "completion_tokens": response.get("eval_count", len(answer.split()))
        }
        
        return answer, token_info
    
    def clear(self):
        """Clear all documents from the index."""
        self.documents = []
        if self.index_path.exists():
            self.index_path.unlink()
        self.document_count = 0
