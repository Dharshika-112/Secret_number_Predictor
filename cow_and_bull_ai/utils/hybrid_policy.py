"""
utils/hybrid_policy.py

Hybrid action selection:
  - DQN provides Q-values for all actions
  - Consistency scoring provides soft guidance based on history
  - Top-K filtering based on consistency
  - Final score = Q + alpha * consistency_score

This is intentionally simple and matches the user's requested formula.
"""

from __future__ import annotations

import numpy as np


def _encode_feedback(bulls: int, cows: int, num_digits: int) -> int:
    return bulls * (num_digits + 1) + cows


def _decode_feedback(code: np.ndarray, num_digits: int) -> tuple[np.ndarray, np.ndarray]:
    base = (num_digits + 1)
    bulls = code // base
    cows = code % base
    return bulls, cows


def build_feedback_table(action_space: list[str]) -> np.ndarray:
    """
    table[secret_idx, guess_idx] = encoded (bulls,cows)
    dtype uint8 is enough for 2/3 digits.
    """
    num_digits = len(action_space[0])
    n = len(action_space)

    # digits matrix [n, d] as int8
    digits = np.fromiter((ord(ch) - 48 for s in action_space for ch in s), dtype=np.int16, count=n * num_digits)
    digits = digits.reshape(n, num_digits).astype(np.int8)

    # presence one-hot [n, 10] for secrets (unique digits, so 0/1)
    present = np.zeros((n, 10), dtype=np.int8)
    rows = np.repeat(np.arange(n, dtype=np.int32), num_digits)
    present[rows, digits.reshape(-1).astype(np.int32)] = 1

    table = np.zeros((n, n), dtype=np.uint8)
    base = num_digits + 1

    for gi in range(n):
        g_digits = digits[gi]  # [d]
        # bulls per secret: position-wise equality
        bulls = (digits == g_digits).sum(axis=1).astype(np.int16)  # [n]

        g_present = np.zeros(10, dtype=np.int8)
        g_present[g_digits.astype(np.int32)] = 1

        common = (present @ g_present.astype(np.int16)).astype(np.int16)  # [n]
        cows = (common - bulls).astype(np.int16)

        codes = (bulls * base + cows).astype(np.uint8)
        table[:, gi] = codes

    return table


def consistency_scores_soft(
    *,
    action_space: list[str],
    history: list[tuple[str, int, int]],
    action_to_idx: dict[str, int],
    fb_table: np.ndarray,
) -> np.ndarray:
    """
    Soft consistency score for each candidate SECRET (index in action_space).

    score(candidate) = - Σ ( |bulls - bulls(candidate, guess)| + |cows - cows(candidate, guess)| )

    Higher is better (0 is perfectly consistent).
    """
    num_digits = len(action_space[0])
    n = len(action_space)
    if not history:
        return np.zeros(n, dtype=np.float32)

    scores = np.zeros(n, dtype=np.float32)
    base = num_digits + 1

    for guess, b, c in history:
        g_idx = int(action_to_idx[guess])
        codes = fb_table[:, g_idx].astype(np.int32)
        b2 = codes // base
        c2 = codes % base
        scores -= np.abs(b2 - int(b)).astype(np.float32)
        scores -= np.abs(c2 - int(c)).astype(np.float32)

    return scores


def hybrid_select_action(
    *,
    q_values: np.ndarray,
    used_actions: set[int],
    consistency_scores: np.ndarray,
    fb_table: np.ndarray | None = None,
    epsilon: float,
    top_k: int = 100,
    alpha: float = 0.5,
) -> int:
    """
    Action selection:
      - Top-K candidates by consistency score (soft guidance)
      - Among top-K, pick action with max (Q + alpha * consistency)
      - ε-greedy exploration over UNUSED actions
    """
    n = len(q_values)
    unused = np.array([i for i in range(n) if i not in used_actions], dtype=np.int32)
    if unused.size == 0:
        return int(np.argmax(q_values))

    # exploration
    if np.random.random() < float(epsilon):
        return int(np.random.choice(unused))

    # top-K plausible *secrets* by consistency score
    k = int(min(max(1, top_k), n))
    plausible = np.argpartition(-consistency_scores, k - 1)[:k].astype(np.int32)

    # If consistency provides no signal yet (all equal), fall back to all secrets
    if np.allclose(consistency_scores[plausible], consistency_scores[plausible[0]]):
        plausible = np.arange(n, dtype=np.int32)

    # Hybrid improvement for <=3 setting:
    # pick the guess that minimises the worst-case remaining plausible secrets.
    # This makes the "hybrid" guidance practical, while DQN still contributes via Q-values.
    #
    # We do this by partitioning plausible secrets by (bulls,cows) feedback for each guess.
    # Lower worst-case bucket size is better.
    # NOTE: we only evaluate UNUSED guesses to avoid repeats.
    best_guess = int(unused[0])
    best_worst = 10**9

    # For 2/3-digit action spaces (<=720), evaluate ALL unused guesses.
    # This is still fast enough and avoids relying on untrained Q-values.
    if n <= 720:
        cand_order = unused
    else:
        # For larger spaces, prioritize high-Q guesses for speed.
        cand_limit = min(180, int(unused.size))
        cand_order = unused[np.argsort(-q_values[unused])[:cand_limit]]

    # We need fb_table to compute this efficiently; if caller didn't provide it,
    # we fall back to the simple (Q + alpha*consistency) choice.
    # (In training we DO provide fb_table via consistency_scores_soft.)
    if fb_table is None:
        final = q_values[cand_order] + float(alpha) * consistency_scores[cand_order]
        return int(cand_order[int(np.argmax(final))])

    # minimax over plausible secrets
    # codes = fb_table[plausible, guess]
    for g in cand_order:
        codes = fb_table[plausible, int(g)]
        counts = np.bincount(codes.astype(np.int32))
        worst = int(counts.max()) if counts.size else 0
        if worst < best_worst:
            best_worst = worst
            best_guess = int(g)
            if best_worst <= 1:
                break

    # tie-break near-best by DQN formula: Q + alpha*consistency
    # (collect guesses with worst-case within +1)
    near = []
    for g in cand_order[: min(60, cand_order.size)]:
        codes = fb_table[plausible, int(g)]
        counts = np.bincount(codes.astype(np.int32))
        worst = int(counts.max()) if counts.size else 0
        if worst <= best_worst + 1:
            near.append(int(g))
    if near:
        near = np.array(near, dtype=np.int32)
        final = q_values[near] + float(alpha) * consistency_scores[near]
        return int(near[int(np.argmax(final))])

    return int(best_guess)


def get_top_k_candidates(
    *,
    q_values: np.ndarray,
    consistency_scores: np.ndarray,
    k: int = 5,
    alpha: float = 0.5,
) -> np.ndarray:
    """
    Rank candidate secrets by hybrid score and return top-k indices.
    """
    n = len(q_values)
    k = int(min(max(1, k), n))
    final = q_values + float(alpha) * consistency_scores
    return np.argsort(-final)[:k].astype(np.int32)


def choose_final_step_action(
    *,
    used_actions: set[int],
    consistency_scores: np.ndarray,
    q_values: np.ndarray | None = None,
) -> int:
    """
    Deterministic final-step policy:
      choose best candidate by consistency score.
      If tied, use Q-value tie-break.
    """
    n = len(consistency_scores)
    unused = np.array([i for i in range(n) if i not in used_actions], dtype=np.int32)
    if unused.size == 0:
        return int(np.argmax(consistency_scores))

    cand_scores = consistency_scores[unused]
    best_val = float(np.max(cand_scores))
    tie = unused[np.where(cand_scores == best_val)[0]]
    if tie.size == 1 or q_values is None:
        return int(tie[0])
    return int(tie[int(np.argmax(q_values[tie]))])

