"""
train/train_hybrid.py

Hybrid training (2-digit -> 3-digit) with accuracy reporting every 1000 episodes.

Prints strict <=3 success rate after each 1000 episodes for 3-digit.
"""

from __future__ import annotations

import os
import json
import time
import numpy as np

from cow_and_bull_ai.env.hybrid_env import HybridBullsAndCowsEnv
from cow_and_bull_ai.models.agent import DQNAgent
from cow_and_bull_ai.utils.hybrid_policy import (
    build_feedback_table,
    consistency_scores_soft,
    hybrid_select_action,
    get_top_k_candidates,
    choose_final_step_action,
)


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
DATA_DIR = os.path.join(ROOT_DIR, "data")


def _ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)


def evaluate_le3(
    agent: DQNAgent,
    env: HybridBullsAndCowsEnv,
    fb_table: np.ndarray,
    n_games: int = 500,
    *,
    top_k: int = 100,
    alpha: float = 0.5,
    report_topk: int = 5,
) -> tuple[float, float]:
    prev_eps = agent.epsilon
    agent.epsilon = 0.0
    exact_wins = 0
    topk_wins = 0
    try:
        for _ in range(n_games):
            state = env.reset()
            info = {"won": False}
            last_cs = None
            last_q = None
            for _ in range(env.max_steps):
                used = env.used_actions()
                cs = consistency_scores_soft(
                    action_space=env.action_space,
                    history=env.history,
                    action_to_idx=env.action_to_idx,
                    fb_table=fb_table,
                )
                q = agent._get_q_values(state)
                last_cs = cs
                last_q = q
                if len(env.history) == env.max_steps - 1:
                    a = choose_final_step_action(used_actions=used, consistency_scores=cs, q_values=q)
                else:
                    a = hybrid_select_action(q_values=q, used_actions=used, consistency_scores=cs, fb_table=fb_table, epsilon=0.0, top_k=top_k, alpha=alpha)
                state, _, done, info = env.step(a)
                if done:
                    break
            if info["won"]:
                exact_wins += 1

            if last_cs is not None and last_q is not None:
                top_idx = get_top_k_candidates(q_values=last_q, consistency_scores=last_cs, k=report_topk, alpha=alpha)
                secret_idx = env.action_to_idx[env.secret]
                if int(secret_idx) in set(top_idx.tolist()):
                    topk_wins += 1
    finally:
        agent.epsilon = prev_eps
    return exact_wins / n_games, topk_wins / n_games


def train_hybrid_phase(
    num_digits: int,
    *,
    episodes: int,
    eval_every: int = 1000,
    eval_games: int = 500,
    lr: float = 5e-4,
    gamma: float = 0.99,
    hidden: int = 384,
    batch_size: int = 128,
    buffer_capacity: int = 80_000,
    target_update: int = 200,
    epsilon_decay: float = 0.9995,
    epsilon_min: float = 0.10,
    top_k: int = 100,
    alpha: float = 0.5,
    save_prefix: str | None = None,
):
    _ensure_dirs()

    env = HybridBullsAndCowsEnv(num_digits=num_digits)
    fb_table = build_feedback_table(env.action_space)

    agent = DQNAgent(
        state_size=env.state_size,
        n_actions=env.n_actions,
        lr=lr,
        gamma=gamma,
        hidden=hidden,
        batch_size=batch_size,
        buffer_capacity=buffer_capacity,
        target_update=target_update,
        epsilon_decay=epsilon_decay,
        epsilon_min=epsilon_min,
    )

    prefix = save_prefix or f"hybrid_{num_digits}digit"
    best_ckpt = os.path.join(RESULTS_DIR, f"best_{prefix}.pt")
    final_ckpt = os.path.join(RESULTS_DIR, f"final_{prefix}.pt")
    history_path = os.path.join(DATA_DIR, f"history_{prefix}.json")

    history = []
    best_acc = -1.0
    t0 = time.time()

    for ep in range(1, episodes + 1):
        state = env.reset()
        done = False
        ep_loss = 0.0
        loss_n = 0

        while not done:
            used = env.used_actions()
            cs = consistency_scores_soft(
                action_space=env.action_space,
                history=env.history,
                action_to_idx=env.action_to_idx,
                fb_table=fb_table,
            )
            q = agent._get_q_values(state)
            if len(env.history) == env.max_steps - 1:
                action = choose_final_step_action(used_actions=used, consistency_scores=cs, q_values=q)
            else:
                action = hybrid_select_action(q_values=q, used_actions=used, consistency_scores=cs, fb_table=fb_table, epsilon=agent.epsilon, top_k=top_k, alpha=alpha)

            next_state, reward, done, info = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step_fn()
            if loss is not None:
                ep_loss += float(loss)
                loss_n += 1
            state = next_state

        agent.decay_epsilon()

        history.append(
            {
                "ep": ep,
                "won": 1.0 if info.get("won") else 0.0,
                "steps": int(env.step_count),
                "loss": float(ep_loss / max(1, loss_n)),
                "epsilon": float(agent.epsilon),
                "candidates_end": int(info.get("new_candidates", -1)),
            }
        )

        if ep % eval_every == 0 or ep == episodes:
            acc, top5 = evaluate_le3(agent, env, fb_table, n_games=eval_games, top_k=top_k, alpha=alpha, report_topk=5)
            elapsed = (time.time() - t0) / 60.0
            print(
                f"[HYBRID {num_digits}-digit] ep {ep:>6}/{episodes} | exact<=3={acc:>6.2%} | top5@3={top5:>6.2%} | eps={agent.epsilon:>.3f} | {elapsed:.1f}m",
                flush=True,
            )
            if acc > best_acc:
                best_acc = acc
                agent.save(best_ckpt)

            with open(history_path, "w", encoding="utf-8") as f:
                json.dump(history, f, indent=2)

    agent.save(final_ckpt)
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return {"num_digits": num_digits, "best_acc_le3": best_acc, "best_ckpt": best_ckpt, "final_ckpt": final_ckpt, "history": history_path}


def run_hybrid_curriculum():
    """
    Runs:
      - 2-digit hybrid warmup
      - 3-digit hybrid training with report every 1000 episodes
    """
    print("\n" + "=" * 70 + "\nHYBRID CURRICULUM: 2-digit -> 3-digit\n" + "=" * 70, flush=True)

    # 2-digit warmup (fast)
    train_hybrid_phase(
        2,
        episodes=3000,
        eval_every=1000,
        eval_games=400,
        hidden=256,
        buffer_capacity=30_000,
        save_prefix="hybrid_2digit",
        top_k=60,
        alpha=0.6,
    )

    # 3-digit (what you asked for)
    train_hybrid_phase(
        3,
        episodes=10_000,
        eval_every=1000,
        eval_games=600,
        hidden=384,
        buffer_capacity=80_000,
        save_prefix="hybrid_3digit",
        top_k=100,
        alpha=0.5,
    )

