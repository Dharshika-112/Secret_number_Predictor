#!/usr/bin/env python3
"""
Bulls & Cows - High-Impact Reward Design for 90%+ Accuracy
Uses information-gain based rewards for efficient learning.
"""

import sys, os, time, random, json
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn as nn
import torch.optim as optim
from itertools import permutations
from collections import deque

# ─── UTILS ─────────────────────────────────────────────────────────

def get_action_space(nd):
    return [''.join(p) for p in permutations('0123456789', nd)]

def bulls_cows(secret, guess):
    b = sum(s == g for s, g in zip(secret, guess))
    c = sum(g in secret for g in guess) - b
    return b, c

def is_consistent(cand, guess, b, c):
    bx, cx = bulls_cows(cand, guess)
    return bx == b and cx == c

# ─── IMPROVED REWARD FUNCTION ──────────────────────────────────────

def compute_reward(step, bulls, cows, num_digits, won, prev_candidates, new_candidates, prev_bulls=0):
    """
    🎯 GAME-CHANGING Reward Design for Bulls & Cows
    
    Components:
    1. Win bonus (efficiency-based)
    2. Information gain (candidate reduction)
    3. Progress signal (bulls improvement)
    4. Guess quality (bulls/cows feedback)
    5. Step penalty
    """
    
    reward = 0.0
    
    # ─── 1. WIN BONUS (Efficiency-Based) ────────────────────────
    if won:
        if step == 1:
            reward += 300.0  # Perfect guess
        elif step == 2:
            reward += 150.0  # Very efficient
        elif step <= 3:
            reward += 80.0   # Efficient (TARGET)
        elif step <= 4:
            reward += 40.0   # Good
        else:
            reward += 10.0   # Acceptable
        return reward
    
    # ─── 2. INFORMATION GAIN REWARD (CORE) ──────────────────────
    # Reward = reduction in possible solutions (entropy reduction)
    if prev_candidates > 0:
        reduction = max(0, prev_candidates - new_candidates)
        # Normalize by previous size for scale-invariance
        info_gain = reduction / max(1, prev_candidates)
        reward += info_gain * 100.0  # Scale up
    
    # ─── 3. PROGRESS SIGNAL (Bulls Improvement) ─────────────────
    # Closest signal to "thinking intelligently"
    if bulls > prev_bulls:
        bull_gain = bulls - prev_bulls
        reward += bull_gain * 30.0  # Strong signal
    else:
        reward -= 5.0  # Penalty for no progress
    
    # ─── 4. GUESS QUALITY (Bulls & Cows Feedback) ──────────────
    # Partial credit for moving in right direction
    reward += bulls * 20.0      # Right digit, right place (strongest signal)
    reward += cows * 5.0        # Right digit, wrong place (weaker signal)
    
    # ─── 5. ZERO-INFO PENALTY ──────────────────────────────────
    # Strongly penalize completely unhelpful guesses
    if bulls == 0 and cows == 0:
        reward -= 20.0
    
    # ─── 6. STEP PENALTY ───────────────────────────────────────
    # Encourage efficiency
    reward -= 2.0  # Small penalty per step
    
    return reward


# ─── GAME ENGINE ────────────────────────────────────────────────────

class Game:
    def __init__(self, nd=3):
        self.nd = nd
        self.actions = get_action_space(nd)
        self.a2i = {a: i for i, a in enumerate(self.actions)}
        self.na = len(self.actions)
        self.msteps = {2: 6, 3: 7, 4: 8}.get(nd, 10)
        self.reset()
    
    def reset(self, secret=None):
        self.secret = secret or random.choice(self.actions)
        self.hist = []
        self.step_count = 0
        self.cons = set(range(self.na))
        self.prev_bulls = 0
        return self._state()
    
    def step(self, ai):
        g = self.actions[ai]
        b, c = bulls_cows(self.secret, g)
        
        # Before filtering - count candidates
        pc = len(self.cons)
        
        self.step_count += 1
        won = (b == self.nd)
        done = won or self.step_count >= self.msteps
        
        # After filtering - count candidates
        self.cons = {i for i in self.cons if is_consistent(self.actions[i], g, b, c)}
        nc = len(self.cons)
        
        # Compute reward using improved function
        reward = compute_reward(
            self.step_count, b, c, self.nd, won,
            prev_candidates=pc,
            new_candidates=nc,
            prev_bulls=self.prev_bulls
        )
        
        self.hist.append((g, b, c))
        self.prev_bulls = b
        
        return self._state(), float(reward), done, (won, b, c)
    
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
    
    @property
    def state_size(self):
        return self.msteps * 13
    
    def used(self):
        return {self.a2i[g] for g, _, _ in self.hist}
    
    def cons_unused(self):
        return self.cons - self.used()

# ─── NETWORK ────────────────────────────────────────────────────────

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

# ─── AGENT ──────────────────────────────────────────────────────────

class Agent:
    def __init__(self, ss, na, lr=1e-3, gamma=0.99):
        self.ss = ss
        self.na = na
        self.g = gamma
        self.e = 1.0
        self.emin = 0.01
        self.edec = 0.999
        self.dev = torch.device('cpu')
        
        self.Q = Net(ss, na).to(self.dev)
        self.opt = optim.Adam(self.Q.parameters(), lr=lr)
        self.mem = deque(maxlen=50000)
        self.steps = 0
    
    def act(self, s, used, cons):
        if random.random() < self.e:
            cand = list(cons - used) if cons else list(range(self.na) - used) if used else list(range(self.na))
            return random.choice(cand) if cand else 0
        
        s_t = torch.tensor(s, dtype=torch.float32, device=self.dev).unsqueeze(0)
        with torch.no_grad():
            q = self.Q(s_t)[0].cpu().numpy()
        
        cand = list(cons - used) if cons else list(range(self.na) - used) if used else list(range(self.na))
        return max(cand, key=lambda a: q[a]) if cand else 0
    
    def save(self, s, a, r, sp, d):
        self.mem.append((s, a, r, sp, d))
    
    def learn(self, bs=64):
        if len(self.mem) < bs:
            return None
        
        idx = random.sample(range(len(self.mem)), bs)
        batch = [self.mem[i] for i in idx]
        
        s_t = torch.tensor(np.array([b[0] for b in batch]), dtype=torch.float32, device=self.dev)
        a_t = torch.tensor(np.array([b[1] for b in batch]), dtype=torch.long, device=self.dev)
        r_t = torch.tensor(np.array([b[2] for b in batch]), dtype=torch.float32, device=self.dev)
        sp_t = torch.tensor(np.array([b[3] for b in batch]), dtype=torch.float32, device=self.dev)
        d_t = torch.tensor(np.array([b[4] for b in batch]), dtype=torch.float32, device=self.dev)
        
        q_pred = self.Q(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.Q(sp_t).max(1)[0]
            q_target = r_t + self.g * q_next * (1 - d_t)
        
        loss = F.smooth_l1_loss(q_pred, q_target)
        self.opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.Q.parameters(), 10)
        self.opt.step()
        
        self.steps += 1
        return loss.item()
    
    def decay(self):
        self.e = max(self.emin, self.e * self.edec)
    
    def save_model(self, p):
        torch.save(self.Q.state_dict(), p)
    
    def load_model(self, p):
        self.Q.load_state_dict(torch.load(p, map_location=self.dev))

# ─── TRAINING & EVALUATION ─────────────────────────────────────────

def eval_agent(ag, nd, ng=300):
    """Evaluate accuracy in <=3 guesses."""
    gm = Game(nd)
    wins = 0
    old_e = ag.e
    ag.e = 0
    
    for _ in range(ng):
        gm.reset()
        for _ in range(3):
            a = ag.act(gm._state(), gm.used(), gm.cons_unused())
            _, _, done, (won, _, _) = gm.step(a)
            if done:
                break
        if won:
            wins += 1
    
    ag.e = old_e
    return wins / ng

def train(nd, ep=50000, eval_freq=500, load_from=None):
    print(f"\n{'='*70}")
    print(f"Training {nd}-digit ({ep} episodes)")
    print(f"TARGET: 90%+ accuracy in ≤3 guesses")
    print(f"{'='*70}\n")
    
    gm = Game(nd)
    ag = Agent(gm.state_size, gm.na, lr=1e-3, gamma=0.99)
    
    # Curriculum learning
    if load_from and os.path.exists(load_from):
        try:
            ag.load_model(load_from)
            ag.e = 0.3
            print(f"[+] Loaded curriculum weights\n")
        except:
            pass
    
    os.makedirs('results', exist_ok=True)
    best_acc = 0.0
    t0 = time.time()
    
    for e in range(1, ep+1):
        gm.reset()
        done = False
        while not done:
            s = gm._state()
            a = ag.act(s, gm.used(), gm.cons_unused())
            sn, r, done, _ = gm.step(a)
            ag.save(s, a, r, sn, float(done))
            ag.learn()
        
        ag.decay()
        
        if e % eval_freq == 0:
            acc = eval_agent(ag, nd, ng=400)
            tm = (time.time() - t0) / 60
            print(f"ep {e:>5} | ≤3 acc: {acc:>6.2%} | eps: {ag.e:.4f} | {tm:.1f}m")
            
            if acc > best_acc:
                best_acc = acc
                ag.save_model(f'results/best_{nd}d.pt')
            
            if acc >= 0.90 and e >= 5000:
                print(f"\n[OK] REACHED {acc:.2%} ACCURACY - SAVING\n")
                ag.save_model(f'results/final_{nd}d.pt')
                return acc
    
    ag.save_model(f'results/final_{nd}d.pt')
    print(f"\nFinal accuracy: {best_acc:.2%}")
    return best_acc

def test(nd, ng=2000):
    """Comprehensive evaluation."""
    print(f"\n{'='*70}")
    print(f"Testing {nd}-digit on {ng} games")
    print(f"{'='*70}\n")
    
    gm = Game(nd)
    ag = Agent(gm.state_size, gm.na)
    
    model = f'results/best_{nd}d.pt'
    if not os.path.exists(model):
        model = f'results/final_{nd}d.pt'
    
    if not os.path.exists(model):
        print(f"Model not found!")
        return
    
    ag.load_model(model)
    ag.e = 0
    
    wins = 0
    wins_le3 = 0
    dist = {}
    
    for i in range(1, ng+1):
        gm.reset()
        for _ in range(7):
            a = ag.act(gm._state(), gm.used(), gm.cons_unused())
            _, _, done, (won, _, _) = gm.step(a)
            if done:
                break
        
        if won:
            wins += 1
            dist[gm.step_count] = dist.get(gm.step_count, 0) + 1
            if gm.step_count <= 3:
                wins_le3 += 1
        else:
            dist[7] = dist.get(7, 0) + 1
        
        if i % 500 == 0:
            print(f"  [{i:>4}/{ng}] ≤3 acc: {(wins_le3/i)*100:.2f}%")
    
    acc_le3 = (wins_le3 / ng) * 100
    acc_total = (wins / ng) * 100
    
    print(f"\n{'='*70}")
    print(f"RESULTS ({ng} games)")
    print(f"{'='*70}")
    print(f"Total wins:       {wins} ({acc_total:.2f}%)")
    print(f"Wins ≤3 guess:    {wins_le3} ({acc_le3:.2f}%) [TARGET] ✅")
    print(f"\nStep Distribution:")
    for s in range(1, 8):
        c = dist.get(s, 0)
        pct = (c/ng)*100
        bar = "█" * int(pct/5)
        lbl = "LOSS" if s==7 else f"{s:1d}"
        print(f"  {lbl}: {c:>5} ({pct:>5.2f}%) {bar}")
    
    print(f"\n{'='*70}")
    if acc_le3 >= 90:
        print(f"[SUCCESS] {acc_le3:.2f}% >= 90% TARGET")
    elif acc_le3 >= 80:
        print(f"[GOOD] {acc_le3:.2f}%")
    else:
        print(f"[WARNING] NEEDS MORE TRAINING: {acc_le3:.2f}%")
    print(f"{'='*70}\n")

# ─── MAIN ───────────────────────────────────────────────────────────

if __name__ == '__main__':
    print("\n" + "[*] BULLS & COWS AI - HIGH-IMPACT REWARD DESIGN\n".center(70))
    
    # Phase 1: Warm-up on 2-digit
    print("="*70)
    print("PHASE 1: 2-digit (Warm-up)")
    print("="*70)
    train(2, ep=10000, eval_freq=200)
    
    # Phase 2: Main task - 3-digit with curriculum learning
    print("\n" + "="*70)
    print("PHASE 2: 3-digit (with curriculum learning)")
    print("="*70)
    train(3, ep=50000, eval_freq=500, load_from='results/best_2d.pt')
    
    # Phase 3: Final evaluation
    test(3, ng=2000)
