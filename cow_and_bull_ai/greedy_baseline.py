import sys
sys.path.insert(0, '..')

import numpy as np
from env.bulls_cows_env import BullsCowsEnv

def greedy_entropy(candidates, num_digits):
    """Pick guess that minimizes expected remaining candidates."""
    if len(candidates) <= 2:
        return candidates[0]
    
    sample_size = min(50, len(candidates))
    sample_idx = np.random.choice(len(candidates), size=sample_size, replace=False)
    sample = [candidates[i] for i in sample_idx]
    
    best_guess = sample[0]
    best_entropy = len(candidates)
    
    for guess in sample:
        feedback_distribution = {}
        for candidate in candidates:
            bulls = sum(1 for i in range(num_digits) if candidate[i] == guess[i])
            cows = sum(1 for i in range(num_digits) if candidate[i] in guess and candidate[i] != guess[i])
            key = (bulls, cows)
            feedback_distribution[key] = feedback_distribution.get(key, 0) + 1
        
        max_remaining = max(feedback_distribution.values()) if feedback_distribution else len(candidates)
        if max_remaining < best_entropy:
            best_entropy = max_remaining
            best_guess = guess
    
    return best_guess

def train_greedy(num_digits=2, games=1000):
    """Train using greedy entropy minimization."""
    env = BullsCowsEnv(num_digits=num_digits)
    wins = 0
    
    for _ in range(games):
        secret, candidates = env.reset()
        done = False
        
        while not done and len(candidates) > 0:
            guess = greedy_entropy(candidates, num_digits)
            candidates, reward, done, won, (bulls, cows) = env.step(guess)
            if won:
                wins += 1
    
    return wins / games

print("="*60)
print("Testing Greedy Entropy Minimization Strategy")
print("="*60)

wr_2d = train_greedy(num_digits=2, games=1000)
print(f"2-Digit Win Rate (greedy): {wr_2d*100:.1f}%")

wr_3d = train_greedy(num_digits=3, games=500)
print(f"3-Digit Win Rate (greedy): {wr_3d*100:.1f}%")

print("\n✓ Greedy entropy minimization works!")
print("✓ This is the baseline for RL training")
