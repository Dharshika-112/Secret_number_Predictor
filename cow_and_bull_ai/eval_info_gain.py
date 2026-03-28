"""
Evaluate the pure consistency + information-gain policy (no learning)
for 2- and 3-digit games under the strict ≤3-guesses constraint.
"""

from __future__ import annotations

import os
import sys
import numpy as np

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from cow_and_bull_ai.env.bulls_and_cows_env import BullsAndCowsEnv
from cow_and_bull_ai.utils.action_utils import consistency_aware_selection


def eval_digits(num_digits: int, max_steps: int = 3) -> dict:
    env = BullsAndCowsEnv(num_digits=num_digits)
    wins = 0
    total = 0

    for secret in env.action_space:
        total += 1
        env.reset(secret=secret)
        state = env._get_state()
        for _ in range(max_steps):
            q = np.zeros(env.n_actions, dtype=np.float32)  # dummy
            a = consistency_aware_selection(
                q,
                env.used_actions(),
                env.consistent_actions(),
                epsilon=0.0,
                action_space=env.action_space,
            )
            state, _, done, info = env.step(a)
            if done:
                break
        if info["won"] and env.step_count <= max_steps:
            wins += 1

    return {"digits": num_digits, "total": total, "wins_le3": wins, "rate_le3": wins / total}


if __name__ == "__main__":
    for nd in (2, 3):
        r = eval_digits(nd, 3)
        print(f"{nd}-digit: <=3 win rate = {r['rate_le3']:.2%}  ({r['wins_le3']}/{r['total']})")

