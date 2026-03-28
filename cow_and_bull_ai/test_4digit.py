"""
Test the trained 4-digit model with digit-level DQN.
Simple inference and performance evaluation.
"""
import os
import sys
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.bulls_and_cows_env import BullsAndCowsEnv
from models.digit_agent import DigitDQNAgent


def test_4digit_model(num_games: int = 100):
    """
    Test the trained 4-digit model.
    
    Args:
        num_games: Number of test games to play
    """
    
    print("=" * 70, flush=True)
    print(f"  🎮 4-DIGIT MODEL EVALUATION ({num_games} games)", flush=True)
    print("=" * 70, flush=True)
    print("", flush=True)
    
    # Setup environment
    env = BullsAndCowsEnv(num_digits=4)
    
    # Load trained agent
    agent = DigitDQNAgent(
        state_size=env.state_size,
        num_digits=4,
        hidden=512,
    )
    
    # Try to find checkpoint
    ckpt_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'best_4digit_optimized.pt'),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'best_4digit.pt'),
    ]
    
    ckpt_path = None
    for path in ckpt_paths:
        if os.path.exists(path):
            ckpt_path = path
            break
    
    if os.path.exists(ckpt_path):
        print(f"✅ Loading checkpoint: {ckpt_path}", flush=True)
        agent.load(ckpt_path)
        print(f"✅ Model loaded successfully!", flush=True)
    else:
        print(f"⚠️  Checkpoint not found: {ckpt_path}", flush=True)
        print(f"   Will use untrained model for testing", flush=True)
    
    print("", flush=True)
    
    # Test metrics
    wins = 0
    total_steps = 0
    steps_list = []
    
    # Disable exploration during testing
    agent.epsilon = 0.0
    
    # Run test games
    for game in range(1, num_games + 1):
        state = env.reset()
        
        for step in range(env.max_steps):
            # Get action from agent
            action = agent.select_action(state, env.used_actions())
            
            # Environment step
            next_state, reward, done, info = env.step(env.action_to_idx[action])
            state = next_state
            
            if done:
                break
        
        # Check if won
        if info['won']:
            wins += 1
            steps_list.append(env.step_count)
            total_steps += env.step_count
        
        # Print progress every 10 games
        if game % 10 == 0:
            current_wr = (wins / game) * 100
            print(f"  Game {game:>3}/{num_games} | Win Rate: {current_wr:>6.2f}% | Avg Steps: {np.mean(steps_list) if steps_list else 0:.2f}", flush=True)
    
    # Final stats
    print("", flush=True)
    print("=" * 70, flush=True)
    print(f"  📊 FINAL RESULTS", flush=True)
    print("=" * 70, flush=True)
    print(f"  Total Games: {num_games}", flush=True)
    print(f"  Wins: {wins}/{num_games}", flush=True)
    print(f"  Win Rate: {(wins/num_games)*100:.2f}%", flush=True)
    
    if steps_list:
        print(f"  Average Steps (wins): {np.mean(steps_list):.2f}", flush=True)
        print(f"  Min Steps: {min(steps_list)}", flush=True)
        print(f"  Max Steps: {max(steps_list)}", flush=True)
    
    print("=" * 70, flush=True)
    
    return {
        'wins': wins,
        'total': num_games,
        'win_rate': (wins / num_games) * 100,
        'avg_steps': np.mean(steps_list) if steps_list else 0,
    }


if __name__ == '__main__':
    num_games = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    result = test_4digit_model(num_games)
    print(f"\n✅ Evaluation complete: {result['win_rate']:.2f}% win rate", flush=True)
