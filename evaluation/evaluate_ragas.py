import os
import pandas as pd
import requests
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from ragas.run_config import RunConfig

# Base directory (this file lives in /evaluation, so go up one level for data)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 1. Judge LLM (Ollama) with a longer timeout
judge_llm = OllamaLLM(model="qwen2.5", temperature=0, timeout=600)
ragas_llm = LangchainLLMWrapper(judge_llm)

# 2. Embeddings
hf_embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
ragas_embeddings = LangchainEmbeddingsWrapper(hf_embeddings)

# 3. Load ground truth and call your API
API_URL = "http://127.0.0.1:8000/ask"
ground_truth_path = os.path.join(BASE_DIR, "ground_truth.csv")
df = pd.read_csv(ground_truth_path)

questions, answers, contexts = [], [], []
print("Generating responses from your RAG API...")
for _, row in df.iterrows():
    payload = {"question": row["question"], "user_id": row["user_id"]}
    response = requests.post(API_URL, json=payload, timeout=600)
    if response.status_code == 200:
        result = response.json()
        questions.append(row["question"])
        answers.append(result["answer"])
        contexts.append([result["context_used"]])
    else:
        questions.append(row["question"])
        answers.append("API Error")
        contexts.append([""])

# 4. Build dataset
data = {
    "question": questions,
    "answer": answers,
    "contexts": contexts,
    "ground_truth": df["expected_answer"].tolist(),
}
dataset = Dataset.from_dict(data)

# 5. Run RAGAS one-at-a-time with a long timeout
print("Running RAGAS evaluation (this will be slow but reliable)...")
result = evaluate(
    dataset,
    metrics=[faithfulness, answer_relevancy, context_precision],
    llm=ragas_llm,
    embeddings=ragas_embeddings,
    run_config=RunConfig(
        timeout=600,
        max_workers=1,
        max_retries=2,
    ),
)

# 6. Save results
df_result = result.to_pandas()
output_path = os.path.join(BASE_DIR, "ragas_results.csv")
df_result.to_csv(output_path, index=False)
print("\n--- RAGAS Evaluation Complete ---")
print(df_result)
print(f"Results saved to '{output_path}'")