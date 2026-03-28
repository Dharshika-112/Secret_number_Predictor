"""
test_3digit_98_percent.py

Comprehensive test for 3-digit Bulls & Cows model targeting 98% accuracy.

Tests:
  - Win rate (total wins)
  - Win rate in <=3 guesses (main metric)
  - Distribution of guesses needed
  - Confidence interval estimation
"""

import os
import sys
import json
import numpy as np
import torch
from itertools import permutations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cow_and_bull_ai.env.bulls_and_cows_env import BullsAndCowsEnv
from cow_and_bull_ai.models.agent import DQNAgent


def test_model_comprehensive(num_digits=3, n_games=2000):
    """Comprehensive test of 3-digit model."""
    
    print("=" * 80)
    print(f"  COMPREHENSIVE 3-DIGIT BULLS & COWS TEST")
    print(f"  Target: 98% win rate in ≤3 guesses")
    print("=" * 80)
    
    # Paths
    model_paths = [
        f'results/best_{num_digits}digit_opt.pt',
        f'results/best_{num_digits}digit.pt',
        f'results/final_{num_digits}digit_opt.pt',
        f'results/final_{num_digits}digit.pt',
    ]
    
    model_path = None
    for p in model_paths:
        if os.path.exists(p):
            model_path = p
            break
    
    if model_path is None:
        print(f"\n  ERROR: No trained 3-digit model found!")
        print(f"  Checked paths:")
        for p in model_paths:
            print(f"    - {p}")
        return None
    
    print(f"\n  Using model: {model_path}")
    print(f"  Testing on {n_games} random games...\n")
    
    # Load model
    env = BullsAndCowsEnv(num_digits=num_digits)
    agent = DQNAgent(
        state_size=env.state_size,
        n_actions=env.n_actions,
        lr=5e-4,
        gamma=0.99,
        batch_size=128,
        target_update=200,
        buffer_capacity=100_000,
        hidden=384,
    )
    
    try:
        agent.load(model_path)
    except Exception as e:
        print(f"  ERROR: Failed to load model: {e}")
        return None
    
    # Disable exploration
    agent.epsilon = 0.0
    
    # Statistics
    wins_total = 0
    wins_le3 = 0
    wins_le2 = 0
    wins_1 = 0
    
    steps_dist = {i: 0 for i in range(1, 9)}
    all_step_counts = []
    
    # Test
    for game_num in range(1, n_games + 1):
        env.reset()
        done = False
        
        for step in range(1, 8):
            action = agent.select_action(
                env._get_state(),
                env.used_actions(),
                env.consistent_actions(),
                action_space=env.action_space,
                use_solver=(num_digits in (2, 3)),
            )
            next_state, reward, done, info = env.step(action)
            
            if done:
                break
        
        # Record results
        if info["won"]:
            wins_total += 1
            if env.step_count <= 3:
                wins_le3 += 1
            if env.step_count <= 2:
                wins_le2 += 1
            if env.step_count == 1:
                wins_1 += 1
            steps_dist[env.step_count] += 1
            all_step_counts.append(env.step_count)
        else:
            steps_dist[7] += 1  # Loss
        
        # Progress
        if game_num % 200 == 0:
            current_le3 = (wins_le3 / game_num) * 100
            print(f"    [{game_num:>4}/{n_games}] Current ≤3 accuracy: {current_le3:.2f}%")
    
    # Calculate statistics
    win_rate_total = (wins_total / n_games) * 100
    win_rate_le3 = (wins_le3 / n_games) * 100
    win_rate_le2 = (wins_le2 / n_games) * 100
    win_rate_1 = (wins_1 / n_games) * 100
    
    # Confidence interval for le3 (95% CI)
    p = wins_le3 / n_games
    se = np.sqrt(p * (1 - p) / n_games)
    ci_lower = max(0, (p - 1.96 * se) * 100)
    ci_upper = min(100, (p + 1.96 * se) * 100)
    
    avg_steps_wins = np.mean(all_step_counts) if all_step_counts else 0
    
    # Print results
    print("\n" + "=" * 80)
    print("  RESULTS")
    print("=" * 80)
    print(f"  Total games:                  {n_games}")
    print(f"  Total wins:                   {wins_total} ({win_rate_total:.2f}%)")
    print()
    print(f"  MAIN METRIC:")
    print(f"  ─────────────────────────────")
    print(f"  Wins in ≤3 guesses:           {wins_le3} ({win_rate_le3:.2f}%)")
    print(f"  95% Confidence Interval:      [{ci_lower:.2f}%, {ci_upper:.2f}%]")
    print()
    print(f"  DETAILED BREAKDOWN:")
    print(f"  ─────────────────────────────")
    print(f"  Wins in 1 guess (perfect):    {wins_1} ({win_rate_1:.2f}%)")
    print(f"  Wins in ≤2 guesses:           {wins_le2} ({win_rate_le2:.2f}%)")
    print(f"  Wins in ≤3 guesses:           {wins_le3} ({win_rate_le3:.2f}%)")
    print()
    print(f"  DISTRIBUTION:")
    print(f"  ─────────────────────────────")
    for step in range(1, 8):
        count = steps_dist[step]
        pct = (count / n_games) * 100
        label = "LOSS" if step == 7 else f"{step} guess{'es' if step > 1 else ''}"
        bar = "█" * int(pct / 2)
        print(f"    {label:15s}: {count:>4} ({pct:>5.2f}%) {bar}")
    
    print(f"  Average steps (wins only):    {avg_steps_wins:.3f}")
    print()
    print("=" * 80)
    
    # Assessment
    print("  ASSESSMENT:")
    print("  ─────────────────────────────")
    if win_rate_le3 >= 98:
        print(f"  ✅ EXCELLENT: {win_rate_le3:.2f}% ≥ 98% TARGET")
        status = "✅ PASS"
    elif win_rate_le3 >= 95:
        print(f"  ✓ GOOD: {win_rate_le3:.2f}% (close to 98% target)")
        status = "⚠️  NEAR TARGET"
    elif win_rate_le3 >= 85:
        print(f"  ⚠ FAIR: {win_rate_le3:.2f}% (needs improvement)")
        status = "⚠️  NEEDS WORK"
    else:
        print(f"  ✗ POOR: {win_rate_le3:.2f}% (requires significant improvement)")
        status = "❌ FAIL"
    
    print(f"\n  Overall Status: {status}")
    print("=" * 80)
    print()
    
    return {
        "num_games": n_games,
        "total_wins": int(wins_total),
        "win_rate_total": float(win_rate_total),
        "wins_le3": int(wins_le3),
        "win_rate_le3": float(win_rate_le3),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "status": status,
        "model_path": model_path,
    }


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--games', type=int, default=2000, help='Number of test games')
    parser.add_argument('--save', type=str, default=None, help='Save results to JSON')
    args = parser.parse_args()
    
    results = test_model_comprehensive(num_digits=3, n_games=args.games)
    
    if results and args.save:
        with open(args.save, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {args.save}")
