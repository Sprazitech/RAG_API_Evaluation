## 📁 Project Structure

- `app.py` — FastAPI RAG API
- `evaluation/` — Evaluation scripts and results
  - `evaluate.py` — Manual keyword-matching evaluation (100% accuracy)
  - `evaluate_ragas.py` — RAGAS framework evaluation
  - `ground_truth.csv` — Test dataset
  - `results.csv` — Manual evaluation output
  - `ragas_results.csv` — RAGAS evaluation output

# RAG API with Evaluation Metrics

A production-ready Retrieval-Augmented Generation (RAG) API built with FastAPI, ChromaDB, and Ollama. This project demonstrates not only how to build a RAG pipeline but also how to rigorously evaluate its performance using quantitative metrics.

## Features
- **Vector Embeddings**: Utilizes `nomic-embed-text` via Ollama to generate high-quality local vector embeddings.
- **Semantic Search**: Implements ChromaDB for fast, efficient semantic search over documents.
- **Metadata Filtering**: Supports multi-user isolation by filtering context based on `user_id`.
- **Evaluation Metrics**: Includes a dedicated evaluation framework (`evaluate.py`) that tests the system's accuracy and latency against a ground truth dataset.

## Vector Search Implementation

The RAG pipeline uses **ChromaDB** as the vector store with **Ollama's `nomic-embed-text`** for local embeddings:

```python
from chromadb.utils import embedding_functions

ollama_ef = embedding_functions.OllamaEmbeddingFunction(
    url="http://localhost:11434/api/embeddings",
    model_name="nomic-embed-text"
)

collection = chroma_client.get_or_create_collection(
    name="profiles",
    embedding_function=ollama_ef
)

## Architecture
1. **Ingestion**: User uploads text via `POST /documents`. The text is converted into **Vector Embeddings** and stored in ChromaDB.
2. **Retrieval**: User asks a question via `POST /ask`. The system performs a **Semantic Search** to find the most relevant chunk.
3. **Generation**: The retrieved context is passed to a local LLM (`qwen2.5`) via Ollama to generate a grounded response.

## Evaluation Metrics
To ensure the reliability of the RAG pipeline, we run an automated evaluation script. 

The `evaluate.py` script:
1. Loads a `ground_truth.csv` dataset containing expected answers.
2. Queries the API and measures response latency.
3. Compares the generated answer to the expected answer.
4. Outputs a `results.csv` file.

**Current Performance:**
- **Accuracy**: 100% (3/3 test cases passed)
- **Average Latency**: ~1250 ms

*(View `results.csv` in the repository for detailed logs)*

## How to Run Locally

1. **Start Ollama** and pull the models:
   ```bash
   ollama pull nomic-embed-text
   ollama pull qwen2.5


## Screenshots

### Swagger UI API Response

![Swagger UI](screenshots/Swagger_UI_API_POST_Response.JPG)

![Swagger UI](screenshots/Swagger_UI_API_ASK_Response.JPG)

### Results Evaluation Metrics

![Results](screenshots/RAG_Results.png)


## Advanced Evaluation with RAGAS

In addition to the manual evaluation (`evaluate.py` → `results.csv`, **100% accuracy**), this project runs the industry-standard RAGAS framework (`evaluate_ragas.py`) using `qwen2.5` as the local judge LLM.

### RAGAS Results (`ragas_results.csv`)

| Question | Faithfulness | Answer Relevancy | Context Precision |
|---|---|---|---|
| What are Jordan's hobbies? | 1.00 | 0.98 | 1.00 |
| What is Jordan's career goal? | 1.00 | 0.91 | 1.00 |
| What is the name of the person? | 1.00 | 1.00 | **0.00** |

**Interpretation:**
- **Faithfulness = 1.0** confirms zero hallucination — every answer is grounded in the retrieved context.
- **Answer Relevancy ≥ 0.90** confirms the answers directly address the questions.
- **Context Precision = 0.0 on the third question** correctly surfaces a real retrieval limitation: the semantic search returned the career-goal chunk for a name query. This is exactly the kind of weakness RAGAS is designed to catch, and it motivates future improvements (e.g., hybrid search or better chunking).

### RAGAS Evaluation Metrics

![RAGAS Results](screenshots/Ragas_results.png)
