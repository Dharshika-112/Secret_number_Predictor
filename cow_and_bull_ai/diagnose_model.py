"""
diagnose_model.py
Debug: see what the trained model is actually doing during inference.
"""
import torch
import torch.nn as nn
import numpy as np
from itertools import permutations
import os

NUM_DIGITS = 3
ALL_ACTIONS = [''.join(map(str, p)) for p in permutations(range(10), NUM_DIGITS)]
NUM_ACTIONS = len(ALL_ACTIONS)
ACTION_TO_IDX = {a: i for i, a in enumerate(ALL_ACTIONS)}

print(f"NUM_ACTIONS computed: {NUM_ACTIONS}")  
assert NUM_ACTIONS == 720, f"Expected 720, got {NUM_ACTIONS}"
print("[OK] 720 actions confirmed\n")


class DQN(nn.Module):
    def __init__(self, input_size=64, hidden=128, num_actions=720):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )
    
    def forward(self, x):
        return self.net(x)


def get_state(guesses_made, max_guesses=5):
    """State from last 2 guesses (fixed size 64)."""
    state = []
    for guess, bulls, cows in guesses_made[-2:]:
        # One-hot encode 3 digits
        for digit_ch in guess:
            oh = [0.0] * 10
            oh[int(digit_ch)] = 1.0
            state.extend(oh)
        # Feedback
        state.append(bulls / NUM_DIGITS)
        state.append(cows / NUM_DIGITS)
    
    # Pad to exactly 64
    while len(state) < 64:
        state.append(0.0)
    return state[:64]


def calculate_feedback(secret, guess):
    """Get bulls and cows."""
    bulls = sum(s == g for s, g in zip(secret, guess))
    cows = sum(g in secret for g in guess) - bulls
    return bulls, cows


# Load model
model_path = 'results/final_3digit_perm.pt'
device = torch.device('cpu')
model = DQN().to(device)

if not os.path.exists(model_path):
    print(f"[ERROR] Model not found at {model_path}")
    exit(1)

model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()
print(f"[OK] Loaded model from {model_path}")

# Test 1 secret, show what model does
secret = '123'
print(f"\n[TEST] Secret: {secret}")
print("=" * 70)

guesses = []
for step in range(1, 8):
    state = get_state(guesses)
    state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
    
    with torch.no_grad():
        q_values = model(state_t)[0].cpu().numpy()
    
    # Get used actions
    used_action_indices = {ACTION_TO_IDX[g] for g, _, _ in guesses}
    
    # Mask used actions
    q_masked = q_values.copy()
    for idx in used_action_indices:
        q_masked[idx] = -1e9
    
    # Best unmasked action
    best_action_idx = np.argmax(q_masked)
    guess = ALL_ACTIONS[best_action_idx]
    
    # Verify action is valid
    if best_action_idx in used_action_indices:
        print(f"[ERROR] Model selected already-used action at step {step}!")
        break
    
    bulls, cows = calculate_feedback(secret, guess)
    guesses.append((guess, bulls, cows))
    
    print(f"Step {step}: Guess={guess}  Bulls={bulls}  Cows={cows}  "
          f"Q-value={q_values[best_action_idx]:.4f}  "
          f"Max valid Q={np.max(q_masked):.4f}")
    
    if bulls == 3:
        print(f"[WIN] Solved in {step} steps!")
        break
else:
    print(f"[LOSS] Ran out of steps")

print()
print("Q-value distribution (first 10 actions):")
for i in range(min(10, NUM_ACTIONS)):
    print(f"  Action {i:3d} ({ALL_ACTIONS[i]}): Q={q_values[i]:8.4f}")
