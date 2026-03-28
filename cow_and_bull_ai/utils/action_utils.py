"""
utils/action_utils.py
Action selection and masking utilities.
"""
import random
import numpy as np


def _bulls_cows(secret: str, guess: str) -> tuple[int, int]:
    bulls = sum(s == g for s, g in zip(secret, guess))
    cows = sum(g in secret for g in guess) - bulls
    return bulls, cows


def _expected_remaining_after_guess(action_space: list[str], consistent_indices: list[int], guess_idx: int) -> float:
    """
    Information-gain proxy:
      Partition consistent secrets by (bulls,cows) feedback for this guess.
      Lower expected remaining size is better.
    """
    guess = action_space[guess_idx]
    buckets: dict[tuple[int, int], int] = {}
    for s_idx in consistent_indices:
        secret = action_space[s_idx]
        key = _bulls_cows(secret, guess)
        buckets[key] = buckets.get(key, 0) + 1
    total = len(consistent_indices)
    return sum((cnt / total) * cnt for cnt in buckets.values()) if total else 0.0


def mask_invalid_actions(q_values: np.ndarray, invalid_indices: list) -> np.ndarray:
    """Set Q-values of invalid (used) actions to -inf so they're never chosen."""
    masked = q_values.copy()
    for idx in invalid_indices:
        masked[idx] = -np.inf
    return masked


def epsilon_greedy(q_values: np.ndarray, valid_actions: list, epsilon: float = 0.1) -> int:
    """
    ε-greedy policy over valid actions only.
    With prob ε → random valid action (exploration)
    With prob 1-ε → argmax Q over valid actions (exploitation)
    """
    if random.random() < epsilon:
        return random.choice(valid_actions)
    best = max(valid_actions, key=lambda a: q_values[a])
    return best


def consistency_aware_selection(
    q_values: np.ndarray,
    used_actions: set,
    consistent_actions: set,
    epsilon: float,
    *,
    action_space: list[str] | None = None,
    info_gain_consistent_limit: int = 900,
    tie_break_topk: int = 12,
    tie_break_q_delta: float = 1e-3,
) -> int:
    """
    Consistency-aware ε-greedy:
      - Candidate pool = consistent_actions (logically possible) minus used
      - Falls back to all unused if consistent set is empty
      - ε-greedy over the candidate pool
    """
    candidates = list(consistent_actions - used_actions)
    if not candidates:
        candidates = [a for a in range(len(q_values)) if a not in used_actions]
    if not candidates:
        candidates = list(range(len(q_values)))

    if random.random() < epsilon:
        return random.choice(candidates)

    masked = np.full(len(q_values), -np.inf, dtype=np.float32)
    for a in candidates:
        masked[a] = q_values[a]

    best_idx = int(np.argmax(masked))

    if action_space is None:
        return best_idx

    num_digits = len(action_space[0]) if action_space else 0
    consistent_indices = list(consistent_actions - used_actions)

    # Tie-break near the top by expected pruning of consistent set.
    cand_sorted = sorted(candidates, key=lambda i: masked[i], reverse=True)[: max(1, min(tie_break_topk, len(candidates)))]
    best_q = masked[best_idx]
    tie_set = [i for i in cand_sorted if (best_q - masked[i]) <= tie_break_q_delta]
    if len(tie_set) >= 2 and 1 <= len(consistent_indices) <= info_gain_consistent_limit:
        best = min(tie_set, key=lambda gi: _expected_remaining_after_guess(action_space, consistent_indices, gi))
        return int(best)

    return best_idx
