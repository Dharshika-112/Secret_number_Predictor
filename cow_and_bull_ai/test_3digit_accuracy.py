"""
test_3digit_accuracy.py

Test 3-digit model accuracy with constraint: Win in <= 3 guesses

This script:
1. Loads the trained model
2. Plays 100-1000 games
3. Checks win rate with <=3 guesses constraint
4. Prints detailed statistics
"""
import os
import sys
import numpy as np
import torch
from itertools import permutations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train.train_3digit_optimized import SimpleDQN, get_state_simple


def test_model(model_path, num_games=100, num_digits=3):
    """Test the model on random games."""
    
    print("=" * 70)
    print("  [TEST] 3-Digit Bulls & Cows Model Evaluation")
    print("=" * 70)
    
    # Setup
    device = torch.device('cpu')
    model = SimpleDQN(64, 30).to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"  Loaded model: {model_path}")
    except FileNotFoundError:
        print(f"  ERROR: Model not found at {model_path}")
        return
    
    model.eval()
    
    # Game setup
    action_space = [''.join(p) for p in permutations('0123456789', num_digits)]
    action_to_idx = {a: i for i, a in enumerate(action_space)}
    max_steps = 7  # For 3-digit
    
    # Statistics
    wins_total = 0
    wins_le3 = 0  # Wins in <= 3 guesses
    avg_steps = 0
    steps_dist = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0}
    
    print(f"  Testing on {num_games} games...")
    print()
    
    for game_num in range(num_games):
        # Random secret
        secret = np.random.choice(action_space)
        
        guesses = []
        won = False
        step_count = 0
        
        for step in range(max_steps):
            step_count = step + 1
            
            # Get state from last 2 guesses
            state = get_state_simple(guesses, num_digits)
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(device)
            
            # Get Q-values
            with torch.no_grad():
                q_values = model(state_tensor)[0].cpu().numpy()
            
            # Mask invalid actions
            used_actions = {action_to_idx[g] for g, _, _ in guesses}
            q_values[list(used_actions)] = -1e9
            
            # Select best action
            action_idx = np.argmax(q_values)
            guess = action_space[action_idx]
            
            # Calculate feedback
            bulls = sum(s == g for s, g in zip(secret, guess))
            cows = sum(g in secret for g in guess) - bulls
            
            guesses.append((guess, bulls, cows))
            
            if bulls == num_digits:
                won = True
                break
        
        # Record results
        if won:
            wins_total += 1
            if step_count <= 3:
                wins_le3 += 1
            steps_dist[step_count] += 1
            avg_steps += step_count
        else:
            steps_dist[7] += 1
    
    # Calculate statistics
    total_win_rate = (wins_total / num_games) * 100
    le3_win_rate = (wins_le3 / num_games) * 100
    avg_steps = avg_steps / wins_total if wins_total > 0 else 0
    
    # Print results
    print("=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  Total games: {num_games}")
    print(f"  Total wins: {wins_total} ({total_win_rate:.1f}%)")
    print(f"  Wins in <=3 guesses: {wins_le3} ({le3_win_rate:.1f}%) [TARGET]")
    print(f"  Average steps (for wins): {avg_steps:.2f}")
    print()
    print("  Distribution:")
    for step in range(1, 8):
        count = steps_dist[step]
        pct = (count / num_games) * 100
        label = "LOSS" if step == 7 else f"{step} steps"
        print(f"    {label:12s}: {count:>4} ({pct:>5.1f}%)")
    print()
    print("=" * 70)
    
    # Success criterion
    if le3_win_rate >= 95:
        print(f"  [SUCCESS] Model achieves {le3_win_rate:.1f}% win rate in <=3 guesses!")
    elif le3_win_rate >= 80:
        print(f"  [GOOD] Model achieves {le3_win_rate:.1f}% win rate in <=3 guesses (target: 95%)")
    else:
        print(f"  [WARNING] Model achieves {le3_win_rate:.1f}% win rate in <=3 guesses (need more training)")
    
    print("=" * 70)


if __name__ == '__main__':
    # Test best model if exists
    best_model = 'results/best_3digit_simple.pt'
    final_model = 'results/final_3digit_simple.pt'
    
    if os.path.exists(best_model):
        test_model(best_model, num_games=100)
    elif os.path.exists(final_model):
        test_model(final_model, num_games=100)
    else:
        print("No trained model found. Run training first.")
