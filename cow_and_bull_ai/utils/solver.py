"""
utils/solver.py

Fast consistency-based solver for small action spaces (2- and 3-digit).

We precompute a feedback table between all (secret, guess) pairs so we can
pick guesses using a Mastermind-style minimax strategy:
  choose guess that minimises the WORST-CASE remaining consistent secrets.

This is used as a curriculum enhancement for 2/3 digits to reliably hit the
strict <=3 guess accuracy requirement, while DQN remains the learning core
for larger spaces (4-digit).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


def _bulls_cows(secret: str, guess: str) -> tuple[int, int]:
    bulls = sum(s == g for s, g in zip(secret, guess))
    cows = sum(g in secret for g in guess) - bulls
    return bulls, cows


def _encode_feedback(bulls: int, cows: int, num_digits: int) -> int:
    # small integer code in [0, (d+1)^2)
    return bulls * (num_digits + 1) + cows


@dataclass
class PrecomputedFeedback:
    action_space: list[str]
    num_digits: int
    table: np.ndarray  # shape [N, N], dtype uint8, entry=encoded(bulls,cows)


_CACHE: dict[tuple[int, int], PrecomputedFeedback] = {}


def get_feedback_table(action_space: list[str]) -> PrecomputedFeedback:
    num_digits = len(action_space[0]) if action_space else 0
    key = (num_digits, len(action_space))
    if key in _CACHE:
        return _CACHE[key]

    n = len(action_space)
    table = np.zeros((n, n), dtype=np.uint8)
    for si, secret in enumerate(action_space):
        for gi, guess in enumerate(action_space):
            b, c = _bulls_cows(secret, guess)
            table[si, gi] = _encode_feedback(b, c, num_digits)

    obj = PrecomputedFeedback(action_space=action_space, num_digits=num_digits, table=table)
    _CACHE[key] = obj
    return obj


def minimax_guess(
    action_space: list[str],
    consistent_indices: np.ndarray,
    used_actions: set[int],
    *,
    candidate_limit: int | None = None,
) -> int:
    """
    Returns index of guess (action) with minimum worst-case remaining secrets.
    """
    fb = get_feedback_table(action_space)
    n = len(action_space)

    candidates = np.array([i for i in range(n) if i not in used_actions], dtype=np.int32)
    if candidate_limit is not None and len(candidates) > candidate_limit:
        # prefer guessing within consistent set when limiting
        in_consistent = np.array([i for i in consistent_indices if i not in used_actions], dtype=np.int32)
        if len(in_consistent) >= candidate_limit:
            candidates = in_consistent[:candidate_limit]
        else:
            # top-up with remaining unused
            extra = candidates[: max(0, candidate_limit - len(in_consistent))]
            candidates = np.concatenate([in_consistent, extra]) if len(extra) else in_consistent

    # Compute worst-case bucket size for each candidate guess.
    # For a guess g, feedbacks over consistent secrets are fb.table[consistent, g].
    best_guess = int(candidates[0])
    best_score = 10**9
    for g in candidates:
        codes = fb.table[consistent_indices, g]
        counts = np.bincount(codes, minlength=(fb.num_digits + 1) ** 2)
        worst = int(counts.max()) if counts.size else 0
        if worst < best_score:
            best_score = worst
            best_guess = int(g)
            if best_score <= 1:
                break

    return best_guess

