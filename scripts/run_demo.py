
import time
import torch

from src.config import Config
from src.inference import InferenceEngine
from src.metrics import (
    synchronize,
    get_gpu_memory,
    get_peak_gpu_memory
)


# 1. Load configuration
config = Config()

# 2. Measure model loading time
synchronize()
start = time.perf_counter()

engine = InferenceEngine(config)
engine.load_model()

synchronize()
load_time = time.perf_counter() - start

# 3. Define prompt
prompt = "Explain the difference between CPU, GPU and NPU."

# 4. Count input tokens
messages = [
    {"role": "user", "content": prompt}
]

formatted_prompt = engine.tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = engine.tokenizer(
    formatted_prompt,
    return_tensors="pt"
)

input_tokens = inputs["input_ids"].shape[-1]

# 5. Measure memory before inference
memory_before = get_gpu_memory()

if torch.cuda.is_available():
    torch.cuda.reset_peak_memory_stats()

# 6. Measure inference latency
synchronize()
start = time.perf_counter()

response = engine.generate(prompt)

synchronize()
latency = time.perf_counter() - start

# 7. Count response tokens
output_tokens = len(
    engine.tokenizer.encode(
        response,
        add_special_tokens=False
    )
)

# 8. Calculate throughput
tokens_per_second = output_tokens / latency

memory_after = get_gpu_memory()
peak_memory = get_peak_gpu_memory()

# 9. Display results
print("\n" + "=" * 50)
print("INFERENCE PERFORMANCE")
print("=" * 50)

print(f"Model: {config.model_name}")
print(f"Device: {config.device}")
print(f"Model load time: {load_time:.2f} s")
print(f"Input tokens: {input_tokens}")
print(f"Output tokens: {output_tokens}")
print(f"Latency: {latency:.3f} s")
print(f"Tokens/second: {tokens_per_second:.2f}")
print(f"GPU memory before: {memory_before:.2f} MB")
print(f"GPU memory after: {memory_after:.2f} MB")
print(f"Peak GPU memory: {peak_memory:.2f} MB")

print("\nGENERATED RESPONSE")
print("-" * 50)
print(response)

import csv
import os
from datetime import datetime

os.makedirs("results", exist_ok=True)

csv_file = "results/performance.csv"

benchmark = {
    "timestamp": datetime.now().isoformat(),
    "model": config.model_name,
    "device": config.device,
    "model_load_time": round(load_time, 3),
    "input_tokens": input_tokens,
    "output_tokens": output_tokens,
    "latency": round(latency, 3),
    "tokens_per_second": round(tokens_per_second, 2),
    "gpu_memory_before_mb": round(memory_before, 2),
    "gpu_memory_after_mb": round(memory_after, 2),
    "peak_gpu_memory_mb": round(peak_memory, 2),
}

file_exists = os.path.isfile(csv_file)

with open(csv_file, "a", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=benchmark.keys()
    )

    if not file_exists:
        writer.writeheader()

    writer.writerow(benchmark)

print(f"\nResults saved to {csv_file}")
