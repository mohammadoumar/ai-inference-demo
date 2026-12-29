
from dataclasses import dataclass


@dataclass
class Config:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_new_tokens: int = 128
    do_sample: bool = False
    device: str = "cuda"
    dtype: str = "float16"
