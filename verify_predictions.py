#!/usr/bin/env python3
"""
TEST & VERIFY AI PREDICTIONS FOR BULLS & COWS

Shows:
  - Whether AI predicts correctly (wins/losses)
  - Step-by-step predictions
  - Accuracy metrics
  - Detailed game trace
"""

import sys, os, random
import numpy as np
import torch

# Simple inline game (no module imports needed)
from itertools import permutations

def get_actions(nd):
    return [''.join(p) for p in permutations('0123456789', nd)]

def bulls_cows(secret, guess):
    b = sum(s == g for s, g in zip(secret, guess))
    c = sum(g in secret for g in guess) - b
    return b, c

def is_consistent(cand, guess, b, c):
    bx, cx = bulls_cows(cand, guess)
    return bx == b and cx == c

# ─────────────────────────────────────────────────────────────────────

class Game:
    def __init__(self, nd=3):
        self.nd = nd
        self.actions = get_actions(nd)
        self.a2i = {a: i for i, a in enumerate(self.actions)}
        self.na = len(self.actions)
        self.msteps = {2: 6, 3: 7, 4: 8}.get(nd, 10)
        self.reset()
    
    def reset(self, secret=None):
        self.secret = secret or random.choice(self.actions)
        self.hist = []
        self.step_count = 0
        self.cons = set(range(self.na))
        self.pb = 0
        return self._state()
    
    def step(self, ai):
        g = self.actions[ai]
        b, c = bulls_cows(self.secret, g)
        
        pc = len(self.cons)
        self.step_count += 1
        won = (b == self.nd)
        done = won or self.step_count >= self.msteps
        
        self.cons = {i for i in self.cons if is_consistent(self.actions[i], g, b, c)}
        nc = len(self.cons)
        
        self.hist.append((g, b, c))
        self.pb = b
        
        return self._state(), float(0), done, (won, b, c)
    
    def _state(self):
        s = []
        for g, b, c in self.hist:
            row = [0]*10
            for ch in g:
                row[int(ch)] = 1
            s.extend(row)
            s.extend([b/self.nd, c/self.nd, 1.0])
        
        while len(s) < self.msteps * 13:
            s.extend([0]*13)
        
        return s[:self.msteps * 13]
    
    def used(self):
        return {self.a2i[g] for g, _, _ in self.hist}
    
    def cons_unused(self):
        return self.cons - self.used()
    
    @property
    def state_size(self):
        return self.msteps * 13

# ─────────────────────────────────────────────────────────────────────

import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self, ss, na):
        super().__init__()
        self.fc1 = nn.Linear(ss, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, na)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

class Agent:
    def __init__(self, ss, na):
        self.ss = ss
        self.na = na
        self.dev = torch.device('cpu')
        self.Q = Net(ss, na).to(self.dev)
    
    def act(self, s, used, cons):
        s_t = torch.tensor(s, dtype=torch.float32, device=self.dev).unsqueeze(0)
        with torch.no_grad():
            q = self.Q(s_t)[0].cpu().numpy()
        
        cand = list(cons - used) if cons else list(range(self.na) - used) if used else list(range(self.na))
        return max(cand, key=lambda a: q[a]) if cand else 0
    
    def load_model(self, p):
        self.Q.load_state_dict(torch.load(p, map_location=self.dev))

# ─────────────────────────────────────────────────────────────────────
# VERIFICATION FUNCTIONS
# ─────────────────────────────────────────────────────────────────────

def verify_single_game(agent, nd, secret=None, verbose=True):
    """
    Play ONE game and show if AI predicts correctly.
    
    Returns: (won, steps, secret, guesses)
    """
    gm = Game(nd)
    gm.reset(secret)
    
    if verbose:
        print(f"\n{'='*70}")
        print(f"Testing Game (Secret: {gm.secret})")
        print(f"{'='*70}")
    
    for step in range(1, gm.msteps + 1):
        s = gm._state()
        a = agent.act(s, gm.used(), gm.cons_unused())
        guess = gm.actions[a]
        
        _, _, done, (won, b, c) = gm.step(a)
        
        if verbose:
            status = "✓ CORRECT!" if won else f"Bulls: {b}, Cows: {c}"
            print(f"  Step {step}: Guess '{guess}' → {status}")
        
        if done:
            break
    
    return {
        'won': gm.hist[-1][1] == nd if gm.hist else False,
        'steps': gm.step_count,
        'secret': gm.secret,
        'guesses': [(g, b, c) for g, b, c in gm.hist],
        'correct': gm.step_count <= 3 if (gm.hist[-1][1] == nd if gm.hist else False) else False
    }

def verify_accuracy(agent, nd, n_games=100, verbose=False):
    """
    Play N games and calculate accuracy.
    
    Returns: {accuracy, wins, correct_le3, distribution, ...}
    """
    print(f"\n{'='*70}")
    print(f"Testing {nd}-Digit AI on {n_games} Random Games")
    print(f"{'='*70}\n")
    
    wins = 0
    wins_le3 = 0
    distrib = {}
    
    for game_num in range(1, n_games + 1):
        result = verify_single_game(agent, nd, secret=None, verbose=False)
        
        if result['won']:
            wins += 1
            distrib[result['steps']] = distrib.get(result['steps'], 0) + 1
            if result['steps'] <= 3:
                wins_le3 += 1
        else:
            distrib[7] = distrib.get(7, 0) + 1
        
        if game_num % 10 == 0 or game_num == n_games:
            current_le3 = (wins_le3 / game_num) * 100
            print(f"  Progress: [{game_num:>3}/{n_games}] ≤3 Accuracy: {current_le3:.1f}%")
    
    # Results
    accuracy_total = (wins / n_games) * 100
    accuracy_le3 = (wins_le3 / n_games) * 100
    
    print(f"\n{'='*70}")
    print(f"RESULTS ({n_games} games)")
    print(f"{'='*70}")
    print(f"Total Wins:              {wins:>4} ({accuracy_total:>6.2f}%)")
    print(f"Wins in ≤3 guesses:      {wins_le3:>4} ({accuracy_le3:>6.2f}%) [TARGET]")
    print(f"\nGuess Distribution:")
    for s in range(1, 8):
        c = distrib.get(s, 0)
        pct = (c/n_games)*100
        bar = "█" * int(pct/5)
        lbl = "LOSS" if s==7 else f"{s}"
        print(f"  Step {lbl}: {c:>4} ({pct:>5.2f}%) {bar}")
    
    print(f"\n{'='*70}")
    if accuracy_le3 >= 90:
        print(f"[SUCCESS] {accuracy_le3:.2f}% >= 90% TARGET")
    elif accuracy_le3 >= 80:
        print(f"[GOOD] {accuracy_le3:.2f}% (close to target)")
    else:
        print(f"[WARNING] {accuracy_le3:.2f}% (needs improvement)")
    print(f"{'='*70}\n")
    
    return {
        'accuracy_total': accuracy_total,
        'accuracy_le3': accuracy_le3,
        'wins': wins,
        'wins_le3': wins_le3,
        'distribution': distrib
    }

def show_step_by_step(agent, nd, secret=None):
    """
    Show detailed step-by-step trace of AI predictions.
    """
    result = verify_single_game(agent, nd, secret=secret, verbose=True)
    
    print(f"\n{'─'*70}")
    print(f"Analysis:")
    print(f"{'─'*70}")
    print(f"Secret: {result['secret']}")
    print(f"Took {result['steps']} guesses")
    
    if result['won']:
        if result['steps'] <= 3:
            print(f"[CORRECT] Won in ≤3 guesses! ✓")
        else:
            print(f"[CORRECT] Won but took {result['steps']} guesses (target is ≤3)")
    else:
        print(f"[LOSS] Failed to guess in {result['steps']} steps")
    
    print(f"\nGuess sequence:")
    for i, (guess, b, c) in enumerate(result['guesses'], 1):
        print(f"  {i}. {guess} → {b} bulls, {c} cows")

# ─────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "="*70)
    print("BULLS & COWS AI - VERIFICATION & TESTING")
    print("="*70)
    
    # Check for models
    model_3d = 'results/best_3d.pt'
    model_2d = 'results/best_2d.pt'
    
    if not os.path.exists(model_3d) and not os.path.exists(model_2d):
        print("\nNo trained models found!")
        print("Run: python train_reward_optimized.py")
        sys.exit(1)
    
    # Load 3-digit model (preferred) or 2-digit
    nd = 3
    model_path = model_3d if os.path.exists(model_3d) else model_2d
    if os.path.exists(model_3d):
        nd = 3
    else:
        nd = 2
    
    print(f"\nLoading {nd}-digit model from: {model_path}")
    
    gm = Game(nd)
    ag = Agent(gm.state_size, gm.na)
    
    try:
        ag.load_model(model_path)
        print(f"[OK] Model loaded successfully\n")
    except Exception as e:
        print(f"[ERROR] Failed to load model: {e}")
        sys.exit(1)
    
    # VERIFICATION OPTIONS
    print("\n" + "="*70)
    print("VERIFICATION OPTIONS")
    print("="*70)
    print("""
1. Quick test (3 example games with step-by-step trace)
   python verify_predictions.py 1

2. Accuracy test (100 random games)
   python verify_predictions.py 2

3. Comprehensive test (500 random games)
   python verify_predictions.py 3

4. Full evaluation (2000 random games - takes ~10 minutes)
   python verify_predictions.py 4

Running default: Quick test (3 games)
    """)
    
    # Parse command line argument
    mode = sys.argv[1] if len(sys.argv) > 1 else "1"
    
    if mode == "1":
        # Quick test - 3 games with details
        print("\n" + "="*70)
        print("MODE 1: Quick Test (3 games with step-by-step trace)")
        print("="*70)
        for i in range(3):
            print(f"\n[Game {i+1}/3]")
            show_step_by_step(ag, nd)
    
    elif mode == "2":
        # 100 games
        verify_accuracy(ag, nd, n_games=100, verbose=False)
    
    elif mode == "3":
        # 500 games
        verify_accuracy(ag, nd, n_games=500, verbose=False)
    
    elif mode == "4":
        # 2000 games
        verify_accuracy(ag, nd, n_games=2000, verbose=False)
    
    else:
        print(f"Unknown mode: {mode}")
        print("Use 1, 2, 3, or 4")

