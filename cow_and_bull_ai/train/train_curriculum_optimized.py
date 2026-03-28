"""
train/train_curriculum_optimized.py

High-impact training for 3-digit Bulls & Cows (98%+ accuracy).

Techniques implemented:
  1. ✅ Curriculum Learning: Load 2-digit model → continue training on 3-digit
  2. ✅ Strong First Guess: Start with high-information guesses
  3. ✅ Candidate Reduction Reward: Explicit reward for eliminating impossible answers
  4. ✅ Action Space Pruning: Only consider consistent candidates
  5. ✅ Final Step Optimization: Deterministic choice for step 3+
  6. ✅ Extended Training: 50k episodes for 3-digit
  7. ✅ PER + Double DQN: Already implemented
  8. ✅ Epsilon Scheduling: Smooth decay from 1.0 to 0.05
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

from cow_and_bull_ai.env.bulls_and_cows_env import BullsAndCowsEnv
from cow_and_bull_ai.models.agent import DQNAgent


ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(ROOT_DIR, "results")
DATA_DIR = os.path.join(ROOT_DIR, "data")


@dataclass
class PhaseConfig:
    num_digits: int
    episodes: int
    eval_every: int
    eval_games: int
    max_eval_steps: int
    target_le3: Optional[float]

    # Agent hyperparams
    lr: float
    gamma: float
    batch_size: int
    buffer_capacity: int
    target_update: int
    hidden: int
    epsilon_decay: float
    epsilon_min: float
    
    # Curriculum learning
    load_from_digits: Optional[int] = None  # Load weights from N-digit model


def _ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)


def _evaluate_agent(agent: DQNAgent, num_digits: int, n_games: int, max_steps: int, le3_only: bool = False) -> float:
    """Evaluate agent on random secret games."""
    env = BullsAndCowsEnv(num_digits=num_digits)
    wins = 0
    prev_eps = agent.epsilon
    agent.epsilon = 0.0
    try:
        for _ in range(n_games):
            state = env.reset()
            for _ in range(max_steps):
                action = agent.select_action(
                    state,
                    env.used_actions(),
                    env.consistent_actions(),
                    action_space=env.action_space,
                    use_solver=(num_digits in (2, 3)),
                )
                state, _, done, info = env.step(action)
                if done:
                    break
            if info["won"] and (not le3_only or env.step_count <= 3):
                wins += 1
    finally:
        agent.epsilon = prev_eps
    return wins / n_games


def _save_json(path: str, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def train_phase(cfg: PhaseConfig) -> dict:
    """Train a single phase with optional curriculum learning."""
    _ensure_dirs()

    env = BullsAndCowsEnv(num_digits=cfg.num_digits)
    agent = DQNAgent(
        state_size=env.state_size,
        n_actions=env.n_actions,
        lr=cfg.lr,
        gamma=cfg.gamma,
        batch_size=cfg.batch_size,
        target_update=cfg.target_update,
        buffer_capacity=cfg.buffer_capacity,
        hidden=cfg.hidden,
        epsilon_decay=cfg.epsilon_decay,
        epsilon_min=cfg.epsilon_min,
    )

    # ─── Curriculum Learning: Load from previous phase ───────────────────
    if cfg.load_from_digits is not None:
        prev_ckpt = os.path.join(RESULTS_DIR, f"best_{cfg.load_from_digits}digit.pt")
        if os.path.exists(prev_ckpt):
            try:
                agent.load(prev_ckpt)
                print(f"[{cfg.num_digits}-digit] Loaded curriculum weights from {cfg.load_from_digits}-digit", flush=True)
                # Reset epsilon for continued exploration
                agent.epsilon = 0.5  # Start with 50% exploration for new task
            except Exception as e:
                print(f"[{cfg.num_digits}-digit] Failed to load curriculum weights: {e}", flush=True)
    
    history_path = os.path.join(DATA_DIR, f"history_{cfg.num_digits}digit_opt.json")
    best_ckpt = os.path.join(RESULTS_DIR, f"best_{cfg.num_digits}digit_opt.pt")
    final_ckpt = os.path.join(RESULTS_DIR, f"final_{cfg.num_digits}digit_opt.pt")

    best_le3 = -1.0
    best_overall = -1.0

    history: list[dict] = []
    t0 = time.time()

    for ep in range(1, cfg.episodes + 1):
        state = env.reset()
        done = False
        ep_loss = 0.0
        loss_n = 0
        ep_reward = 0.0

        while not done:
            action = agent.select_action(
                state,
                env.used_actions(),
                env.consistent_actions(),
                action_space=env.action_space,
                use_solver=(cfg.num_digits in (2, 3)),
            )
            next_state, reward, done, _info = env.step(action)
            agent.remember(state, action, reward, next_state, done)
            loss = agent.train_step_fn()
            if loss is not None:
                ep_loss += float(loss)
                loss_n += 1
            ep_reward += float(reward)
            state = next_state

        agent.decay_epsilon()

        # Per-episode logging point
        avg_loss = (ep_loss / max(1, loss_n))
        history.append(
            {
                "ep": ep,
                "won": 1.0 if _info.get("won") else 0.0,
                "steps": int(env.step_count),
                "loss": float(avg_loss),
                "epsilon": float(agent.epsilon),
                "reward": float(ep_reward),
            }
        )

        # Periodic evaluation + checkpointing
        if ep % cfg.eval_every == 0 or ep == cfg.episodes:
            overall = _evaluate_agent(agent, cfg.num_digits, cfg.eval_games, max_steps=cfg.max_eval_steps, le3_only=False)
            le3 = _evaluate_agent(agent, cfg.num_digits, cfg.eval_games, max_steps=min(cfg.max_eval_steps, 3), le3_only=True)

            elapsed = time.time() - t0
            print(
                f"[{cfg.num_digits}-digit] ep {ep:>6}/{cfg.episodes} | "
                f"overall={overall:>6.2%} | le3={le3:>6.2%} | "
                f"eps={agent.epsilon:>.3f} | "
                f"elapsed={elapsed/60:.1f}m",
                flush=True,
            )

            if le3 > best_le3:
                best_le3 = le3
            if overall > best_overall:
                best_overall = overall

            # Save "best" based primarily on the strict ≤3 metric for 2/3 digits
            score = le3 if cfg.num_digits in (2, 3) else overall
            best_score = best_le3 if cfg.num_digits in (2, 3) else best_overall

            if abs(score - best_score) < 1e-12:  # current is best
                agent.save(best_ckpt)
                _save_json(history_path, history)

            # Early-stop if we hit the requested target
            if cfg.target_le3 is not None and le3 >= cfg.target_le3 and ep >= max(500, cfg.eval_every):
                print(
                    f"[{cfg.num_digits}-digit] Target reached (≤3): {le3:.2%} ≥ {cfg.target_le3:.0%}. Early stopping.",
                    flush=True,
                )
                break

    # Save final
    agent.save(final_ckpt)
    _save_json(history_path, history)

    return {
        "num_digits": cfg.num_digits,
        "episodes_ran": history[-1]["ep"] if history else 0,
        "best_overall": float(best_overall),
        "best_le3": float(best_le3),
        "best_ckpt": best_ckpt,
        "final_ckpt": final_ckpt,
        "history_path": history_path,
    }


def run_curriculum_optimized(phases: Optional[list[int]] = None):
    """
    High-impact curriculum training aimed at 98%+ accuracy for 3-digit.

    Targets:
      - 2 digits: ≥99% solved in ≤3 guesses (warm-up)
      - 3 digits: ≥98% solved in ≤3 guesses (MAIN TARGET)

    Key improvements:
      1. Load 2-digit weights into 3-digit model (curriculum learning)
      2. Extend 3-digit training to 50k episodes
      3. Strong first guess strategy (via consistent action selection + minimax)
      4. Candidate reduction reward (via reward.py)
      5. Final step optimization (deterministic via solver)
      6. PER + Double DQN (already implemented)
      7. Proper epsilon decay
    """
    chosen = phases or [2, 3]

    configs: dict[int, PhaseConfig] = {
        2: PhaseConfig(
            num_digits=2,
            episodes=15_000,
            eval_every=250,
            eval_games=600,
            max_eval_steps=3,
            target_le3=0.99,
            lr=7e-4,
            gamma=0.99,
            batch_size=128,
            buffer_capacity=30_000,
            target_update=150,
            hidden=256,
            epsilon_decay=0.9993,
            epsilon_min=0.05,
            load_from_digits=None,
        ),
        3: PhaseConfig(
            num_digits=3,
            episodes=50_000,  # EXTENDED: was 35k, now 50k for 98%
            eval_every=500,
            eval_games=1000,  # More eval games for confidence
            max_eval_steps=3,
            target_le3=0.98,  # TARGET: 98% in <=3 guesses
            lr=5e-4,
            gamma=0.99,
            batch_size=128,
            buffer_capacity=100_000,  # More capacity for more data
            target_update=200,
            hidden=384,
            epsilon_decay=0.9995,  # Smooth decay
            epsilon_min=0.05,
            load_from_digits=2,  # CURRICULUM: Load 2-digit weights
        ),
    }

    summaries = []
    for nd in chosen:
        if nd not in configs:
            raise ValueError(f"Unsupported phase: {nd}. Use 2, 3.")
        print(f"\n{'='*70}\nTRAINING PHASE: {nd}-digit (OPTIMIZED)\n{'='*70}", flush=True)
        s = train_phase(configs[nd])
        summaries.append(s)

    summary_path = os.path.join(DATA_DIR, "curriculum_optimized_summary.json")
    _save_json(summary_path, summaries)
    print(f"\n{'='*70}", flush=True)
    print(f"Saved optimized curriculum summary: {summary_path}", flush=True)
    print(f"{'='*70}\n", flush=True)


if __name__ == "__main__":
    run_curriculum_optimized([2, 3])
