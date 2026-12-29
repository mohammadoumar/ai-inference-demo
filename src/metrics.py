
import time
import torch


def synchronize():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def get_gpu_memory():
    if not torch.cuda.is_available():
        return 0.0

    return torch.cuda.memory_allocated() / 1024**2


def get_peak_gpu_memory():
    if not torch.cuda.is_available():
        return 0.0

    return torch.cuda.max_memory_allocated() / 1024**2
