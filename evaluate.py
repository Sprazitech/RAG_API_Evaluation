import csv
import time
import requests
import pandas as pd

# Assuming your FastAPI is running on localhost:8000
API_URL = "http://127.0.0.1:8000/ask"

def load_ground_truth(filepath="ground_truth.csv"):
    df = pd.read_csv(filepath)
    return df.to_dict('records')

def evaluate_system():
    test_cases = load_ground_truth()
    results = []
    correct_count = 0
    
    print(f"Starting evaluation on {len(test_cases)} test cases...")

    for case in test_cases:
        payload = {"question": case["question"], "user_id": case["user_id"]}
        
        # Measure Latency
        start_time = time.time()
        try:
            response = requests.post(API_URL, json=payload)
            latency = round((time.time() - start_time) * 1000, 2) # ms
            
            if response.status_code == 200:
                actual_answer = response.json().get("answer", "")
                
                # Practical matching: check if core concepts appear (case-insensitive)
                actual_lower = actual_answer.lower()
                expected_lower = case["expected_answer"].lower()
                
                # Skip tiny words like "a", "to", "and"
                expected_keywords = [w for w in expected_lower.split() if len(w) > 3] 
                
                if expected_keywords:
                    matches = sum(1 for word in expected_keywords if word in actual_lower)
                    # If at least 60% of the expected keywords appear, we count it as a match
                    is_correct = (matches / len(expected_keywords)) >= 0.6
                else:
                    is_correct = False
                
                if is_correct:
                    correct_count += 1
                    
                results.append({
                    "Question": case["question"],
                    "Expected": case["expected_answer"],
                    "Actual": actual_answer.strip().replace("\n", " "),
                    "Match": "Yes" if is_correct else "No",
                    "Latency_ms": latency
                })
            else:
                results.append({
                    "Question": case["question"],
                    "Expected": case["expected_answer"],
                    "Actual": f"API Error: {response.status_code}",
                    "Match": "No",
                    "Latency_ms": latency
                })
                
        except requests.exceptions.RequestException as e:
            print(f"Error connecting to API: {e}")
            results.append({
                "Question": case["question"],
                "Expected": case["expected_answer"],
                "Actual": "Connection Error",
                "Match": "No",
                "Latency_ms": 0
            })

    # Save to CSV
    df_results = pd.DataFrame(results)
    df_results.to_csv("results.csv", index=False)
    
    # Calculate Metrics
    accuracy = (correct_count / len(test_cases)) * 100
    avg_latency = df_results["Latency_ms"].mean()
    
    print(f"\n--- Evaluation Complete ---")
    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Average Latency: {avg_latency:.2f} ms")
    print(f"Results saved to 'results.csv'")

if __name__ == "__main__":
    evaluate_system()