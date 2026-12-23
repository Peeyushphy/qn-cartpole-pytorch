from collections import deque
import random
from typing import Deque, NamedTuple
import numpy as np


class Transition(NamedTuple):
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    terminated: bool


class ReplayBuffer:
    """Uniform FIFO experience replay."""

    def __init__(self, capacity: int, seed: int | None = None):
        self.memory: Deque[Transition] = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def add(self, state, action, reward, next_state, terminated):
        self.memory.append(Transition(
            np.asarray(state, dtype=np.float32).copy(),
            int(action),
            float(reward),
            np.asarray(next_state, dtype=np.float32).copy(),
            bool(terminated),
        ))

    def sample(self, batch_size: int):
        batch = self.rng.sample(self.memory, batch_size)
        return Transition(*zip(*batch))

    def __len__(self):
        return len(self.memory)
