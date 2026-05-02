import re
import time
import json
from datasets import load_dataset

# =========================
# (a) PARSER
# =========================
def parse_gsm8k_response(response: str):
    if response is None:
        return None

    # prioritize #### format
    match = re.search(r'####\s*(-?\d+\.?\d*)', response)
    if match:
        try:
            return float(match.group(1))
        except:
            return None

    # fallback: last number in string
    matches = re.findall(r'-?\d+\.?\d*', response)
    if not matches:
        return None

    try:
        return float(matches[-1])
    except:
        return None


# =========================
# MODEL GENERATION (EDIT THIS)
# =========================
def generate_response(prompt: str):
    """
    Replace this with your actual model call.
    Example for HuggingFace or local LLaMA setup.
    """
    # ---- PLACEHOLDER ----
    return "The answer is 42. #### 42"
    # ---------------------


# =========================
# (b) EVALUATION SCRIPT
# =========================
def evaluate():
    dataset = load_dataset("gsm8k", "main", split="test")

    results = []
    failures = []

    start_time = time.time()

    for example in dataset:
        question = example["question"]

        prompt = f"Q: {question}\nA:"

        response = generate_response(prompt)

        pred = parse_gsm8k_response(response)

        # extract ground truth
        try:
            answer = float(example["answer"].split("####")[-1].strip())
        except:
            answer = None

        correct = (pred == answer)

        record = {
            "question": question,
            "response": response,
            "prediction": pred,
            "answer": answer,
            "correct": correct
        }

        results.append(record)

        if pred is None:
            failures.append(record)

    end_time = time.time()

    # =========================
    # (d) THROUGHPUT
    # =========================
    total_time = end_time - start_time
    throughput = len(dataset) / total_time

    # =========================
    # (b) METRICS
    # =========================
    accuracy = sum(r["correct"] for r in results) / len(results)

    # =========================
    # (c) PARSE FAILURES
    # =========================
    num_failures = len(failures)

    # =========================
    # SAVE RESULTS
    # =========================
    with open("gsm8k_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # =========================
    # (e) PERFORMANCE SUMMARY
    # =========================
    print("\n=== PERFORMANCE ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Throughput: {throughput:.2f} examples/sec")

    # =========================
    # (c) FAILURE REPORT
    # =========================
    print("\n=== PARSE FAILURES ===")
    print(f"Number of failures: {num_failures}")

    if num_failures > 0:
        print("\nSample failures:")
        for f in failures[:5]:
            print("\n---")
            print("Response:", f["response"])
            print("Parsed:", f["prediction"])

    # =========================
    # (f) ERROR ANALYSIS
    # =========================
    incorrect = [r for r in results if not r["correct"]]
    sample_errors = incorrect[:10]

    print("\n=== ERROR ANALYSIS (SAMPLES) ===")
    for e in sample_errors[:5]:
        print("\n---")
        print("Q:", e["question"])
        print("Model:", e["response"])
        print("Pred:", e["prediction"], "| GT:", e["answer"])

    print("\n=== SUMMARY TEXT (for writeup) ===")
    print(f"""
The model achieved an accuracy of {accuracy:.2%} on GSM8K with a throughput of {throughput:.2f} examples per second.
There were {num_failures} parsing failures. Common issues include missing final numeric answers, multiple numbers in responses,
and outputs written in non-numeric formats. The model also frequently makes arithmetic or reasoning errors even when the explanation appears correct.
""")


# =========================
# RUN EVERYTHING
# =========================
if __name__ == "__main__":
    evaluate()
    