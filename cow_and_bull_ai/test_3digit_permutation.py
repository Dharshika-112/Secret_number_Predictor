"""
test_3digit_permutation_accuracy.py

Test permutation-based 3-digit model accuracy.

Constraint: Win in ≤3 guesses (professional target)
"""
import os
import sys
import numpy as np
import torch
from itertools import permutations

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train.train_3digit_permutation import DQN, NUM_ACTIONS, ALL_ACTIONS, ACTION_TO_IDX


def test_model_accuracy(model_path, num_games=100, num_digits=3):
    """Test model on random games."""
    
    print("=" * 70)
    print("  [TEST] 3-Digit Permutation Model Evaluation")
    print("=" * 70)
    print(f"  Model: {os.path.basename(model_path)}")
    print(f"  Games: {num_games}")
    print(f"  Target: 95%+ accuracy in ≤3 guesses")
    print("=" * 70)
    print()
    
    # Load model
    device = torch.device('cpu')
    model = DQN(64, 128, NUM_ACTIONS).to(device)
    
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"[OK] Loaded model from {model_path}")
    except FileNotFoundError:
        print(f"[ERROR] Model not found at {model_path}")
        return
    
    model.eval()
    
    # Statistics
    total_wins = 0
    wins_le3 = 0  # Wins in ≤3 guesses
    avg_steps_for_wins = 0
    steps_distribution = {1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0, 7: 0, 'loss': 0}
    
    print(f"Testing on {num_games} random games...\n")
    
    for game_num in range(num_games):
        # Random secret
        secret = np.random.choice(ALL_ACTIONS)
        
        guesses = []
        won = False
        
        for step in range(1, 8):
            # State from last 2 guesses
            state = []
            for guess, bulls, cows in guesses[-2:]:
                for digit_ch in guess:
                    oh = [0.0] * 10
                    oh[int(digit_ch)] = 1.0
                    state.extend(oh)
                state.append(bulls / num_digits)
                state.append(cows / num_digits)
            
            # Pad to 64
            while len(state) < 64:
                state.append(0.0)
            state = state[:64]
            
            # Get Q-values
            state_t = torch.FloatTensor(state).unsqueeze(0).to(device)
            with torch.no_grad():
                q_values = model(state_t)[0].cpu().numpy()
            
            # Mask used actions
            used_indices = {ACTION_TO_IDX[g] for g, _, _ in guesses}
            for idx in used_indices:
                q_values[idx] = -1e9
            
            # Select best available
            action_idx = np.argmax(q_values)
            if q_values[action_idx] < -1e8:  # All masked
                # Shouldn't happen, but fall back to first available
                for i in range(NUM_ACTIONS):
                    if i not in used_indices:
                        action_idx = i
                        break
            
            guess = ALL_ACTIONS[action_idx]
            
            # Feedback
            bulls = sum(s == g for s, g in zip(secret, guess))
            cows = sum(g in secret for g in guess) - bulls
            
            guesses.append((guess, bulls, cows))
            
            if bulls == num_digits:
                won = True
                total_wins += 1
                if step <= 3:
                    wins_le3 += 1
                steps_distribution[step] += 1
                avg_steps_for_wins += step
                break
        
        if not won:
            steps_distribution['loss'] += 1
    
    # Calculate final statistics
    total_wr = (total_wins / num_games) * 100
    le3_wr = (wins_le3 / num_games) * 100
    avg_steps = avg_steps_for_wins / total_wins if total_wins > 0 else 0
    
    # Print results
    print("=" * 70)
    print("  RESULTS")
    print("=" * 70)
    print(f"  Total games: {num_games}")
    print(f"  Total wins: {total_wins} ({total_wr:.1f}%)")
    print(f"  Wins in ≤3 guesses: {wins_le3} ({le3_wr:.1f}%) [TARGET: 95%+]")
    print(f"  Average steps (for wins): {avg_steps:.2f}")
    print()
    print("  Distribution:")
    for step in range(1, 8):
        count = steps_distribution[step]
        pct = (count / num_games) * 100
        print(f"    {step} step{'s' if step > 1 else ' '}: {count:>4} ({pct:>5.1f}%)")
    print(f"    Losses: {steps_distribution['loss']:>4} ({(steps_distribution['loss']/num_games)*100:>5.1f}%)")
    print()
    print("=" * 70)
    
    # Success check
    if le3_wr >= 95:
        print(f"  [SUCCESS!] Model achieves {le3_wr:.1f}% accuracy in ≤3 guesses ✅")
    elif le3_wr >= 80:
        print(f"  [GOOD] {le3_wr:.1f}% accuracy (target: 95%)")
    else:
        print(f"  [NEEDS TRAINING] {le3_wr:.1f}% accuracy")
    
    print("=" * 70)


if __name__ == '__main__':
    # Test best model if exists
    model_paths = [
        'results/best_3digit_perm.pt',
        'results/final_3digit_perm.pt',
    ]
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            print()
            test_model_accuracy(model_path, num_games=100)
            break
    else:
        print("[ERROR] No trained model found. Run training first.")
