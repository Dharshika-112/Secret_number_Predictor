"""
models/replay_buffer.py
Experience Replay Buffers.

ReplayBuffer          — uniform random sampling
PrioritizedReplayBuffer — samples high-TD-error transitions more often
"""
import random
import numpy as np
from collections import namedtuple

Transition = namedtuple('Transition', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """Uniform experience replay."""
    def __init__(self, capacity: int = 50_000):
        self.capacity = capacity
        self.buffer: list = []
        self.pos = 0

    def push(self, state, action, reward, next_state, done):
        t = Transition(state, action, reward, next_state, done)
        if len(self.buffer) < self.capacity:
            self.buffer.append(t)
        else:
            self.buffer[self.pos] = t
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int) -> list:
        return random.sample(self.buffer, batch_size)

    def __len__(self):
        return len(self.buffer)


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay (PER).
    Transitions with higher |TD error| are sampled more often → faster learning.

    alpha: controls how much prioritisation is used (0 = uniform, 1 = full priority)
    beta:  importance-sampling correction (annealed from 0.4 → 1.0 during training)
    """
    def __init__(self, capacity: int = 100_000, alpha: float = 0.6):
        self.capacity   = capacity
        self.alpha      = alpha
        self.buffer: list = []
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.pos        = 0

    def push(self, state, action, reward, next_state, done):
        t            = Transition(state, action, reward, next_state, done)
        max_priority = float(self.priorities.max()) if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append(t)
        else:
            self.buffer[self.pos] = t
        self.priorities[self.pos] = max_priority
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int, beta: float = 0.4):
        n     = len(self.buffer)
        probs = self.priorities[:n] ** self.alpha
        probs /= probs.sum()

        # Allow replacement if batch_size > n (early in training)
        replace = batch_size > n
        indices = np.random.choice(n, batch_size, p=probs, replace=replace)
        samples = [self.buffer[i] for i in indices]

        # Importance-sampling weights to correct for sampling bias
        weights = (n * probs[indices]) ** (-beta)
        weights /= weights.max()
        return samples, indices, weights.astype(np.float32)

    def update_priorities(self, indices, td_errors):
        for idx, err in zip(indices, td_errors):
            self.priorities[idx] = abs(float(err)) + 1e-6

    def __len__(self):
        return len(self.buffer)
