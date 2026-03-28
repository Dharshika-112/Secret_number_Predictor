"""
test/test_dqn.py
Evaluation and prediction tracing for trained DQN agents.

Outputs:
  - Win rate over N games
  - Average steps to win
  - Steps distribution (histogram)
  - Per-game prediction trace showing AI reasoning
  - Q-value confidence at each step
"""
import os
import sys
import numpy as np
from collections import Counter

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)

from cow_and_bull_ai.env.bulls_and_cows_env import BullsAndCowsEnv
from cow_and_bull_ai.models.agent import DQNAgent

CKPT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')

HIDDEN = {2: 256, 3: 384, 4: 512}


# ------------------------------------------------------------------ #
def load_agent(num_digits: int) -> tuple:
    env = BullsAndCowsEnv(num_digits=num_digits)
    for fname in [f'best_{num_digits}digit.pt', f'final_{num_digits}digit.pt']:
        path = os.path.join(CKPT_DIR, fname)
        if os.path.exists(path):
            agent = DQNAgent(
                state_size=env.state_size,
                n_actions=env.n_actions,
                hidden=HIDDEN.get(num_digits, 512),
            )
            agent.load(path)
            agent.epsilon = 0.0   # pure greedy — no random exploration
            print(f"  Loaded: {path}")
            return agent, env
    print(f"  [!] No checkpoint found for {num_digits}-digit in {CKPT_DIR}")
    return None, env


# ------------------------------------------------------------------ #
def evaluate(num_digits: int, n_games: int = 1000) -> dict:
    """Run n_games and collect accuracy metrics."""
    agent, env = load_agent(num_digits)
    if agent is None:
        return {}

    wins  = 0
    steps_list = []
    dist  = Counter()

    for _ in range(n_games):
        state = env.reset()
        for _ in range(env.max_steps):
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
        if info['won']:
            wins += 1
            steps_list.append(env.step_count)
            dist[env.step_count] += 1

    win_rate  = wins / n_games
    avg_steps = float(np.mean(steps_list)) if steps_list else env.max_steps

    return {
        'num_digits':         num_digits,
        'n_games':            n_games,
        'wins':               wins,
        'win_rate':           win_rate,
        'avg_steps_on_win':   avg_steps,
        'steps_distribution': dict(sorted(dist.items())),
    }


# ------------------------------------------------------------------ #
def print_report(r: dict):
    nd = r['num_digits']
    print(f"\n{'-'*60}")
    print(f"  {nd}-digit Bulls & Cows — Evaluation Report")
    print(f"{'-'*60}")
    print(f"  Games played   : {r['n_games']}")
    print(f"  Wins           : {r['wins']}")
    print(f"  Win Rate       : {r['win_rate']:.2%}")
    print(f"  Avg Steps(win) : {r['avg_steps_on_win']:.2f}")
    print(f"\n  Steps distribution:")
    for steps, count in r['steps_distribution'].items():
        pct = count / r['n_games'] * 100
        bar = '#' * int(pct / 2)
        print(f"    {steps:>2} guess(es): {bar:<30} {count:>5}  ({pct:.1f}%)")
    print(f"{'-'*60}")


# ------------------------------------------------------------------ #
def trace_game(num_digits: int, secret: str = None):
    """
    Show the AI's full prediction trace for one game.
    Displays Q-value confidence and how the consistent set shrinks.
    """
    agent, env = load_agent(num_digits)
    if agent is None:
        return

    state = env.reset(secret)
    print(f"\n  Secret: [hidden]  ({num_digits}-digit game)")
    print(f"\n  {'Step':<5} {'Guess':<8} {'Bulls':>6} {'Cows':>6} "
          f"{'Reward':>8} {'Consistent':>11} {'Q-conf':>8}")
    print(f"  {'-'*60}")

    for step in range(env.max_steps):
        # Get Q-values before stepping
        q_vals = agent._get_q_values(state)
        consistent = env.consistent_actions()
        used       = env.used_actions()

        action = agent.select_action(state, used, consistent, action_space=env.action_space, use_solver=(num_digits in (2, 3)))

        # Q-confidence: how much higher is the chosen action vs average of consistent set
        cand_q = [q_vals[a] for a in consistent if a not in used] or [q_vals[action]]
        q_conf = q_vals[action] - float(np.mean(cand_q))

        state, reward, done, info = env.step(action)

        print(
            f"  {step+1:<5} {info['guess']:<8} "
            f"{info['bulls']:>6} {info['cows']:>6} "
            f"{reward:>8.1f} "
            f"{info['consistent_count']:>11} "
            f"{q_conf:>8.3f}"
        )
        if done:
            break

    result = "✓ SOLVED" if info['won'] else "✗ FAILED"
    print(f"\n  {result} in {env.step_count} step(s)  |  Secret was: {env.secret}")
    print(f"  {'-'*60}")


# ------------------------------------------------------------------ #
if __name__ == '__main__':
    for nd in [2, 3, 4]:
        print(f"\n{'='*60}")
        print(f"  Evaluating {nd}-digit model  (1000 games)")
        print(f"{'='*60}")
        r = evaluate(nd, n_games=1000)
        if r:
            print_report(r)
            print(f"\n  Prediction trace ({nd}-digit):")
            trace_game(nd)
            print()
            # Show 3 more traces with fixed secrets for reproducibility
            samples = {2: ['12', '89', '34'], 3: ['123', '456', '789'],
                       4: ['1234', '5678', '9012']}
            for s in samples.get(nd, []):
                trace_game(nd, secret=s)
