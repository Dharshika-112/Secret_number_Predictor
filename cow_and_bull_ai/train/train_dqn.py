"""
train/train_dqn.py

Curriculum training runner:
  - Trains permutation-based Dueling Double DQN + PER (see `models/agent.py`)
  - Phase order: 2-digit → 3-digit → 4-digit
  - Tracks both overall win rate and strict win-rate-in-≤3-guesses (your target)
  - Saves:
      results/best_{N}digit.pt
      results/final_{N}digit.pt
      data/history_{N}digit.json
      data/curriculum_summary.json
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass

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
    target_le3: float | None

    # Agent hyperparams
    lr: float
    gamma: float
    batch_size: int
    buffer_capacity: int
    target_update: int
    hidden: int
    epsilon_decay: float
    epsilon_min: float


def _ensure_dirs():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)


def _evaluate_agent(agent: DQNAgent, num_digits: int, n_games: int, max_steps: int, le3_only: bool = False) -> float:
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

    history_path = os.path.join(DATA_DIR, f"history_{cfg.num_digits}digit.json")
    best_ckpt = os.path.join(RESULTS_DIR, f"best_{cfg.num_digits}digit.pt")
    final_ckpt = os.path.join(RESULTS_DIR, f"final_{cfg.num_digits}digit.pt")

    best_le3 = -1.0
    best_overall = -1.0

    history: list[dict] = []
    t0 = time.time()

    for ep in range(1, cfg.episodes + 1):
        state = env.reset()
        done = False
        ep_loss = 0.0
        loss_n = 0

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


def run_curriculum(phases: list[int] | None = None):
    """
    Default targets (your requirement):
      - 2 digits: ≥99% solved in ≤3 guesses
      - 3 digits: ≥96% solved in ≤3 guesses

    Notes:
      - 4 digits is much harder for ≤3 guesses, so we train for stability/overall win rate.
    """
    chosen = phases or [2, 3, 4]

    # Practical configs that converge quickly on CPU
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
        ),
        3: PhaseConfig(
            num_digits=3,
            episodes=35_000,
            eval_every=500,
            eval_games=800,
            max_eval_steps=3,
            target_le3=0.96,
            lr=5e-4,
            gamma=0.99,
            batch_size=128,
            buffer_capacity=80_000,
            target_update=200,
            hidden=384,
            epsilon_decay=0.9995,
            epsilon_min=0.08,
        ),
        4: PhaseConfig(
            num_digits=4,
            episodes=60_000,
            eval_every=1000,
            eval_games=800,
            max_eval_steps=8,
            target_le3=None,
            lr=4e-4,
            gamma=0.99,
            batch_size=128,
            buffer_capacity=120_000,
            target_update=250,
            hidden=512,
            epsilon_decay=0.9996,
            epsilon_min=0.10,
        ),
    }

    summaries = []
    for nd in chosen:
        if nd not in configs:
            raise ValueError(f"Unsupported phase: {nd}. Use 2, 3, 4.")
        print(f"\n{'='*70}\nTRAINING PHASE: {nd}-digit\n{'='*70}", flush=True)
        s = train_phase(configs[nd])
        summaries.append(s)

    summary_path = os.path.join(DATA_DIR, "curriculum_summary.json")
    _save_json(summary_path, summaries)
    print(f"\nSaved curriculum summary: {summary_path}", flush=True)

