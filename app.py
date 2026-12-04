from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import chromadb
from chromadb.utils import embedding_functions
import ollama

app = FastAPI(title="RAG API with Evaluation Metrics")

# 1. Initialize ChromaDB (Local, free)
chroma_client = chromadb.Client()

# Use Ollama for local embeddings
ollama_ef = embedding_functions.OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="nomic-embed-text"
)

collection = chroma_client.get_or_create_collection(
    name="profiles", 
    embedding_function=ollama_ef
)

class Document(BaseModel):
    text: str
    user_id: str

class Query(BaseModel):
    question: str
    user_id: str = None

@app.post("/documents")
def add_document(doc: Document):
    """Adds a document with metadata for filtering."""
    collection.add(
        documents=[doc.text],
        metadatas=[{"user_id": doc.user_id}],
        ids=[f"id_{doc.user_id}_{len(doc.text)}"]
    )
    return {"status": "success", "message": "Document added"}

@app.post("/ask")
def ask_question(query: Query):
    """Performs Semantic Search and generates an answer."""
    where_filter = {"user_id": query.user_id} if query.user_id else None
    
    # 1. Retrieval (Semantic Search)
    results = collection.query(
        query_texts=[query.question],
        n_results=1,
        where=where_filter
    )
    
    if not results['documents'] or not results['documents'][0]:
        raise HTTPException(status_code=404, detail="No context found")
        
    context = results['documents'][0][0]
    
    # 2. Generation (Using local LLM)
    prompt = f"Context: {context}\n\nQuestion: {query.question}\n\nAnswer based ONLY on the context:"
    
    response = ollama.chat(model='qwen2.5', messages=[
        {'role': 'user', 'content': prompt}
    ])
    
    return {
        "question": query.question,
        "answer": response['message']['content'],
        "context_used": context
    }