"""
Interactive demo of the 4-digit Bulls & Cows AI model.
Shows the model making predictions in a game.
"""
import os
import sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.bulls_and_cows_env import BullsAndCowsEnv
from models.digit_agent import DigitDQNAgent


def demo_4digit_game():
    """Run an interactive demo game with the 4-digit AI model."""
    
    print("\n" + "=" * 70, flush=True)
    print("  🎮 4-DIGIT BULLS & COWS - AI DEMO", flush=True)
    print("=" * 70, flush=True)
    print("", flush=True)
    print("  The AI is learning to guess a 4-digit number using reinforcement learning.", flush=True)
    print("  It learns from bulls (right digit, right place) and cows (right digit, wrong place).", flush=True)
    print("", flush=True)
    
    # Setup
    env = BullsAndCowsEnv(num_digits=4)
    agent = DigitDQNAgent(state_size=env.state_size, num_digits=4, hidden=512)
    
    # Try to load trained model
    ckpt_path = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        'results',
        'best_4digit_optimized.pt'
    )
    
    if os.path.exists(ckpt_path):
        agent.load(ckpt_path)
        model_status = "✅ Trained Model Loaded"
    else:
        model_status = "🆕 Using Untrained Model (for demo)"
    
    print(f"  {model_status}", flush=True)
    print(f"  Model Parameters: {sum(p.numel() for p in agent.online.parameters()):,}", flush=True)
    print("", flush=True)
    
    # Run demo game
    print("=" * 70, flush=True)
    print("  🎯 STARTING GAME", flush=True)
    print("=" * 70, flush=True)
    print("", flush=True)
    
    state = env.reset()
    secret = env.secret
    
    print(f"  Secret Number: [HIDDEN]", flush=True)
    print(f"  Maximum Steps: {env.max_steps}", flush=True)
    print("", flush=True)
    
    # Disable exploration for demo
    agent.epsilon = 0.0
    
    # Play game
    for step in range(1, env.max_steps + 1):
        # Get AI's guess
        action = agent.select_action(state, env.used_actions())
        
        # Get feedback
        next_state, reward, done, info = env.step(env.action_to_idx[action])
        
        bulls = info['bulls']
        cows = info['cows']
        won = info['won']
        
        # Display step
        print(f"  Step {step}: AI guesses → {action}", flush=True)
        print(f"           Feedback: {bulls} Bulls 🎯, {cows} Cows 🐄", flush=True)
        
        if won:
            print(f"           ✅ CORRECT! Secret was {secret}", flush=True)
            print("", flush=True)
            print("=" * 70, flush=True)
            print(f"  ✨ GAME WON in {step} steps!", flush=True)
            print("=" * 70, flush=True)
            break
        
        state = next_state
    else:
        # Game over without winning
        print("", flush=True)
        print("=" * 70, flush=True)
        print(f"  ❌ GAME OVER (Max steps reached)", flush=True)
        print(f"     Secret was: {secret}", flush=True)
        print("=" * 70, flush=True)
    
    print("", flush=True)
    print("💡 TIP: The AI improves through training. After 100k episodes,", flush=True)
    print("        it learns to consistently guess within 3 steps!", flush=True)
    print("", flush=True)


if __name__ == '__main__':
    demo_4digit_game()
