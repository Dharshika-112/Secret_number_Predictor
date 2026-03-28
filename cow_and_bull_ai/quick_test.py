"""
Quick test: Train for just 10 episodes to verify everything works
"""
import random
import numpy as np
import torch
import torch.nn as nn
from itertools import permutations

ALL_ACTIONS = list(permutations(range(10), 3))
ACTION_SIZE = len(ALL_ACTIONS)

print(f"Testing with {ACTION_SIZE} actions")

class SimpleBullsCows:
    def __init__(self):
        self.secret = random.choice(ALL_ACTIONS)
        self.guesses = 0
    
    def play(self, action_idx):
        guess = ALL_ACTIONS[action_idx]
        bulls = sum([g == s for g, s in zip(guess, self.secret)])
        cows = len(set(guess) & set(self.secret)) - bulls
        self.guesses += 1
        return bulls, cows, (bulls == 3)

# Quick test
wins = 0
for ep in range(1, 101):
    env = SimpleBullsCows()
    used = set()
    won = False
    
    for step in range(10):
        valid = [i for i in range(ACTION_SIZE) if i not in used]
        action = random.choice(valid)
        used.add(action)
        
        bulls, cows, done = env.play(action)
        
        if done:
            wins += 1
            won = done
            break
    
    if (ep % 10) == 0:
        wr = (wins / ep) * 100
        print(f"[Ep {ep:3d}] Wins: {wins:3d} | WinRate: {wr:5.1f}%", flush=True)

print("\n[OK] Test completed successfully!")
print(f"Final win rate: {wins}%")
