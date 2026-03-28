"""
test/test_hybrid.py

Evaluate hybrid checkpoints with strict <=3 constraint.
Prints accuracy for N games.
"""

from __future__ import annotations

import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(ROOT_DIR))

from cow_and_bull_ai.env.hybrid_env import HybridBullsAndCowsEnv
from cow_and_bull_ai.models.agent import DQNAgent
from cow_and_bull_ai.utils.hybrid_policy import (
    build_feedback_table,
    consistency_scores_soft,
    hybrid_select_action,
    choose_final_step_action,
    get_top_k_candidates,
)


RESULTS_DIR = os.path.join(ROOT_DIR, "results")


def evaluate(
    num_digits: int,
    n_games: int = 1000,
    *,
    ckpt_name: str | None = None,
    top_k: int = 100,
    alpha: float = 0.5,
    report_topk: int = 5,
) -> tuple[float, float]:
    env = HybridBullsAndCowsEnv(num_digits=num_digits)
    fb = build_feedback_table(env.action_space)

    agent = DQNAgent(state_size=env.state_size, n_actions=env.n_actions, hidden=256 if num_digits == 2 else 384)
    ckpt = ckpt_name or f"best_hybrid_{num_digits}digit.pt"
    path = os.path.join(RESULTS_DIR, ckpt)
    agent.load(path)
    agent.epsilon = 0.0

    wins = 0
    topk_hits = 0
    for _ in range(n_games):
        state = env.reset()
        info = {"won": False}
        last_cs = None
        last_q = None
        for _ in range(env.max_steps):
            used = env.used_actions()
            cs = consistency_scores_soft(action_space=env.action_space, history=env.history, action_to_idx=env.action_to_idx, fb_table=fb)
            q = agent._get_q_values(state)
            last_cs = cs
            last_q = q
            if len(env.history) == env.max_steps - 1:
                a = choose_final_step_action(used_actions=used, consistency_scores=cs, q_values=q)
            else:
                a = hybrid_select_action(q_values=q, used_actions=used, consistency_scores=cs, fb_table=fb, epsilon=0.0, top_k=top_k, alpha=alpha)
            state, _, done, info = env.step(a)
            if done:
                break
        if info["won"]:
            wins += 1
        if last_cs is not None and last_q is not None:
            t = get_top_k_candidates(q_values=last_q, consistency_scores=last_cs, k=report_topk, alpha=alpha)
            if env.action_to_idx[env.secret] in set(t.tolist()):
                topk_hits += 1

    return wins / n_games, topk_hits / n_games


if __name__ == "__main__":
    for nd in (2, 3):
        exact, top5 = evaluate(nd, 200, top_k=60 if nd == 2 else 100, alpha=0.6 if nd == 2 else 0.5, report_topk=5)
        print(f"{nd}-digit hybrid exact<=3 over 200 games: {exact:.2%} | top5@3: {top5:.2%}")

