import csv
import os
import re
import random
import collections
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

IN_PATH  = "/kaggle/input/datasets/aaloksingh11/hydra-data/test_A_ground_truth.csv"
OUT_PATH = "/kaggle/working/test_A_base_results.csv"
if not os.path.exists(IN_PATH):
    IN_PATH, OUT_PATH = "data/test_A_ground_truth.csv", "data/test_A_base_results.csv"

MODEL_ID = "Qwen/Qwen3.5-4B"
SAMPLE_N = 1000
SYSTEM_PROMPT = (
    "Classify the market regime as exactly one of TREND, RANGE, or CRISIS. "
    "Reply in this format only:\n"
    "REGIME: <label>\n"
    "ROUTE: <trend_momentum|mean_reversion|cash>\n"
    "WHY: <one sentence>"
)


def calculate_metrics(y_true, y_pred):
    """Accuracy, macro-F1 and CRISIS recall. UNKNOWN predictions count as wrong."""
    total = len(y_true)
    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / total if total > 0 else 0.0

    classes = ['TREND', 'RANGE', 'CRISIS']
    f1_scores = []
    crisis_recall = 0.0

    for c in classes:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)

        if c == 'CRISIS':
            crisis_recall = recall

    return accuracy, sum(f1_scores) / len(classes), crisis_recall


def evaluate_baseline():
    print(f"Loading test data from {IN_PATH} ...")
    prompts, ground_truths = [], []
    with open(IN_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            prompts.append(row['prompt'])
            ground_truths.append(row['target_regime_30'])

    random.seed(42)
    idx = random.sample(range(len(prompts)), min(SAMPLE_N, len(prompts)))
    prompts = [prompts[i] for i in idx]
    ground_truths = [ground_truths[i] for i in idx]

    dist = collections.Counter(ground_truths)
    majority = max(dist.values()) / len(ground_truths) * 100
    print(f"Test distribution: {dict(dist)}  |  majority-class baseline: {majority:.1f}%")

    print(f"Loading {MODEL_ID} (this may take a few minutes)...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    model.eval()
    print(f"Device: {model.device}")

    predictions = []
    print(f"Running zero-shot evaluation on {len(prompts)} rows...")

    for i, prompt in enumerate(prompts):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(text, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=32,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

        match = re.search(r"REGIME:\s*(TREND|RANGE|CRISIS)", response, re.IGNORECASE)
        predictions.append(match.group(1).upper() if match else "UNKNOWN")

        if i == 0:
            print(f"\nSAMPLE PROMPT:\n{prompt[:150]}...\n")
            print(f"SAMPLE RAW OUTPUT:\n{response}\n")
            print(f"PARSED: {predictions[0]} | TRUE: {ground_truths[0]}\n")
        elif (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(prompts)}...")

    format_rate = sum(1 for p in predictions if p != "UNKNOWN") / len(predictions) * 100
    acc, macro_f1, crisis_recall = calculate_metrics(ground_truths, predictions)

    print("\n--- BASELINE RESULTS (TEST SET A) ---")
    print(f"Rows evaluated:    {len(predictions)}")
    print(f"Majority baseline: {majority:.2f}%")
    print(f"Valid format rate: {format_rate:.1f}%")
    print(f"Accuracy:          {acc*100:.2f}%")
    print(f"Macro-F1:          {macro_f1:.2f}")
    print(f"CRISIS recall:     {crisis_recall*100:.2f}%")
    print(f"Prediction spread: {dict(collections.Counter(predictions))}")
    print("------------------------------------")

    with open(OUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["prompt", "target_regime_30", "base_pred"])
        writer.writerows(zip(prompts, ground_truths, predictions))

    print(f"Results saved to {OUT_PATH}")



    evaluate_baseline()
