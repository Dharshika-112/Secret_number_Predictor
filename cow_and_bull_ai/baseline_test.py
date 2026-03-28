import sys
sys.path.insert(0, '..')

import numpy as np
from env.bulls_cows_env import BullsCowsEnv

def baseline_test(num_digits=2, games=100):
    env = BullsCowsEnv(num_digits=num_digits)
    wins = 0
    
    for _ in range(games):
        secret, candidates = env.reset()
        done = False
        
        while not done and len(candidates) > 0:
            guess = np.random.choice(candidates)
            candidates, reward, done, won, (bulls, cows) = env.step(guess)
            if won:
                wins += 1
    
    return wins / games

print("🟢 2-Digit Baseline (random from candidates):", baseline_test(2, 100))
print("🟢 3-Digit Baseline (random from candidates):", baseline_test(3, 100))
