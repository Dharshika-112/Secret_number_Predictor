"""
demo.py — Test AI prediction with specific secret numbers.
Shows step-by-step guesses, bulls/cows feedback, and whether AI solves in ≤3 tries.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env.bulls_and_cows_env import BullsAndCowsEnv
from models.agent import DQNAgent

CKPT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
HIDDEN   = {2: 256, 3: 384, 4: 512}

# ── Test secrets per digit count ──────────────────────────────────────
TEST_SECRETS = {
    2: ['12', '89', '30', '47', '56'],
    3: ['123', '456', '789', '305', '817'],
    4: ['1234', '5678', '9012', '3047', '8521'],
}


def load_agent(num_digits: int):
    env = BullsAndCowsEnv(num_digits=num_digits)
    for fname in [f'best_{num_digits}digit.pt', f'final_{num_digits}digit.pt']:
        path = os.path.join(CKPT_DIR, fname)
        if os.path.exists(path):
            agent = DQNAgent(
                state_size=env.state_size,
                n_actions=env.n_actions,
                hidden=HIDDEN[num_digits],
            )
            agent.load(path)
            agent.epsilon = 0.0   # pure greedy — no randomness
            return agent, env
    return None, env


def run_demo(num_digits: int, secrets: list, max_show_trials: int = 3):
    agent, env = load_agent(num_digits)
    if agent is None:
        print(f"  [!] No checkpoint for {num_digits}-digit yet. Train first.")
        return

    sep = '─' * 58
    print(f"\n{'='*58}")
    print(f"  {num_digits}-DIGIT BULLS & COWS — AI PREDICTION DEMO")
    print(f"{'='*58}")

    total, wins_in_3 = 0, 0

    for secret in secrets:
        total += 1
        state = env.reset(secret)

        print(f"\n  Secret: {secret}  (hidden from AI)")
        print(f"  {sep}")
        print(f"  {'Try':<5} {'Guess':<10} {'🐂 Bulls':>9} {'🐄 Cows':>8} {'Reward':>9} {'Possible left':>14}")
        print(f"  {sep}")

        solved_in = None
        for trial in range(1, env.max_steps + 1):
            action = agent.select_action(state, env.used_actions(), env.consistent_actions())
            state, reward, done, info = env.step(action)

            bulls    = info['bulls']
            cows     = info['cows']
            guess    = info['guess']
            left     = info['consistent_count']

            # Visual indicators
            bull_str = f"{bulls} {'✓' * bulls}"
            cow_str  = f"{cows}"

            print(f"  {trial:<5} {guess:<10} {bull_str:>9} {cow_str:>8} {reward:>9.1f} {left:>14}")

            if done:
                solved_in = trial
                break

        print(f"  {sep}")
        if info['won']:
            tag = f"✅ SOLVED in {solved_in} try/tries"
            if solved_in <= 3:
                wins_in_3 += 1
                tag += "  ← within 3 tries!"
        else:
            tag = f"❌ FAILED  (secret was {secret})"
        print(f"  {tag}")

    # Summary
    print(f"\n  {'─'*40}")
    print(f"  Secrets tested  : {total}")
    print(f"  Solved in ≤3    : {wins_in_3}/{total}  ({wins_in_3/total:.0%})")
    print(f"  {'─'*40}\n")


# ── Main ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # Check which checkpoints exist
    available = []
    for nd in [2, 3, 4]:
        for fname in [f'best_{nd}digit.pt', f'final_{nd}digit.pt']:
            if os.path.exists(os.path.join(CKPT_DIR, fname)):
                available.append(nd)
                break

    if not available:
        print("\n  No checkpoints found. Run:  python main.py train")
        sys.exit(0)

    print(f"\n  Available models: {available}")

    for nd in available:
        run_demo(nd, TEST_SECRETS[nd])
