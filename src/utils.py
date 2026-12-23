import random
import numpy as np
import torch


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def linear_epsilon(step: int, start: float, end: float, decay_steps: int) -> float:
    fraction = min(step / max(1, decay_steps), 1.0)
    return start + fraction * (end - start)
