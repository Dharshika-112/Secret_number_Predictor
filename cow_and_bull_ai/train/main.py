import sys
sys.path.insert(0, '..')

import torch
import numpy as np
from env.bulls_cows_env import BullsCowsEnv
from utils.encoding import encode_state, get_state_size
from models.dqn_model import DQNAgent

def train(num_digits=2, episodes=15000):
    env = BullsCowsEnv(num_digits=num_digits)
    state_size = get_state_size(num_digits)
    max_candidates = {2: 90, 3: 720, 4: 5040}.get(num_digits, 100)
    
    agent = DQNAgent(state_size, num_actions=max_candidates, learning_rate=0.001)
    
    wins = 0
    wins_le3 = 0
    total_reward = 0
    
    for episode in range(1, episodes + 1):
        secret, candidates = env.reset()
        done = False
        
        while not done and len(candidates) > 0:
            if len(candidates) <= 100:
                cand_subset = candidates
            else:
                idx = np.random.choice(len(candidates), size=min(100, len(candidates)), replace=False)
                cand_subset = [candidates[i] for i in idx]
            
            state = encode_state(cand_subset, '', 0, 0, env.step_count, num_digits)
            
            if np.random.random() < agent.epsilon:
                action_idx = np.random.randint(0, len(cand_subset))
            else:
                state_tensor = torch.tensor([state], dtype=torch.float32).to(agent.device)
                with torch.no_grad():
                    q_vals = agent.network(state_tensor)[0][:len(cand_subset)]
                action_idx = q_vals.argmax().item()
            
            guess = cand_subset[action_idx]
            candidates, reward, done, won, (bulls, cows) = env.step(guess)
            
            next_state = encode_state(candidates if len(candidates) > 0 else cand_subset, guess, bulls, cows, env.step_count, num_digits)
            agent.replay_buffer.add(state, action_idx, reward, next_state, done)
            
            agent.train_batch(batch_size=64)
            total_reward += reward
            
            if won:
                wins += 1
                if env.step_count <= 3:
                    wins_le3 += 1
        
        agent.decay_epsilon()
        
        if episode % 500 == 0:
            wr = wins / episode * 100
            wr_le3 = wins_le3 / episode * 100
            avg_reward = total_reward / episode
            print(f"Ep {episode}/{episodes} | WR: {wr:.1f}% | WR≤3: {wr_le3:.1f}% | Avg R: {avg_reward:.1f} | ε: {agent.epsilon:.4f}")
    
    return agent, wins / episodes, wins_le3 / episodes

if __name__ == "__main__":
    print("="*70)
    print("Training 2-Digit Bulls & Cows (Dueling DQN)")
    print("="*70)
    agent, wr, wr_le3 = train(num_digits=2, episodes=15000)
    print(f"\n✓ Final: WR={wr*100:.1f}%  |  WR≤3={wr_le3*100:.1f}%")
    agent.save('../results/best_2digit.pt')

