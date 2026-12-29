
import os
import csv
import time
import statistics
from datetime import datetime

import torch
import pandas as pd

from src.config import Config
from src.inference import InferenceEngine


# --------------------------------------------------
# Configuration
# --------------------------------------------------

NUM_WARMUP_RUNS = 1
NUM_MEASURED_RUNS = 3

PROMPTS = [
    "Explain the difference between CPU, GPU and NPU.",
    "What is inference optimization in large language models?",
    "Explain how quantization reduces model memory consumption.",
    "What is the purpose of a KV cache in transformer models?",
    "Explain the difference between prefill and decode."
]


# --------------------------------------------------
# Initialize model
# --------------------------------------------------

config = Config()

engine = InferenceEngine(config)

print("Loading model...")
start = time.perf_counter()

engine.load_model()

if torch.cuda.is_available():
    torch.cuda.synchronize()

model_load_time = time.perf_counter() - start

print(f"Model loaded in {model_load_time:.2f} seconds")


# --------------------------------------------------
# Warm-up
# --------------------------------------------------

print("\nRunning warm-up...")

for i in range(NUM_WARMUP_RUNS):
    engine.generate(PROMPTS[0])

if torch.cuda.is_available():
    torch.cuda.synchronize()

print("Warm-up completed.")


# --------------------------------------------------
# Benchmark
# --------------------------------------------------

results = []

total_runs = len(PROMPTS) * NUM_MEASURED_RUNS
run_number = 0

print("\nStarting benchmark...\n")

for prompt_id, prompt in enumerate(PROMPTS, start=1):

    for repeat in range(1, NUM_MEASURED_RUNS + 1):

        run_number += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()

        response = engine.generate(prompt)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        latency = time.perf_counter() - start

        # Count input tokens
        messages = [
            {"role": "user", "content": prompt}
        ]

        formatted_prompt = engine.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )

        input_tokens = engine.tokenizer(
            formatted_prompt,
            return_tensors="pt"
        )["input_ids"].shape[-1]

        # Count generated tokens
        output_tokens = len(
            engine.tokenizer.encode(
                response,
                add_special_tokens=False
            )
        )

        throughput = output_tokens / latency if latency > 0 else 0

        result = {
            "timestamp": datetime.now().isoformat(),
            "prompt_id": prompt_id,
            "repeat": repeat,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_seconds": latency,
            "tokens_per_second": throughput
        }

        results.append(result)

        print(
            f"Run {run_number}/{total_runs} | "
            f"Prompt {prompt_id} | "
            f"Repeat {repeat} | "
            f"Latency: {latency:.3f}s | "
            f"Throughput: {throughput:.2f} tokens/s"
        )


# --------------------------------------------------
# Results and statistics
# --------------------------------------------------

df = pd.DataFrame(results)

latencies = df["latency_seconds"].tolist()
throughputs = df["tokens_per_second"].tolist()

summary = {
    "total_runs": len(df),
    "average_latency": statistics.mean(latencies),
    "min_latency": min(latencies),
    "max_latency": max(latencies),
    "latency_std": statistics.stdev(latencies),
    "average_throughput": statistics.mean(throughputs),
    "min_throughput": min(throughputs),
    "max_throughput": max(throughputs),
    "throughput_std": statistics.stdev(throughputs)
}


# --------------------------------------------------
# Save results
# --------------------------------------------------

os.makedirs("results", exist_ok=True)

runs_file = "results/benchmark_runs.csv"
summary_file = "results/benchmark_summary.csv"

df.to_csv(runs_file, index=False)

summary_df = pd.DataFrame([summary])
summary_df.to_csv(summary_file, index=False)


# --------------------------------------------------
# Display summary
# --------------------------------------------------

print("\n" + "=" * 55)
print("REPEATED INFERENCE BENCHMARK SUMMARY")
print("=" * 55)

print(f"Total measured runs: {summary['total_runs']}")

print("\nLATENCY")
print(f"Average: {summary['average_latency']:.3f} seconds")
print(f"Minimum: {summary['min_latency']:.3f} seconds")
print(f"Maximum: {summary['max_latency']:.3f} seconds")
print(f"Std dev: {summary['latency_std']:.3f} seconds")

print("\nTHROUGHPUT")
print(f"Average: {summary['average_throughput']:.2f} tokens/s")
print(f"Minimum: {summary['min_throughput']:.2f} tokens/s")
print(f"Maximum: {summary['max_throughput']:.2f} tokens/s")
print(f"Std dev: {summary['throughput_std']:.2f} tokens/s")

print("\nFILES SAVED")
print(runs_file)
print(summary_file)
