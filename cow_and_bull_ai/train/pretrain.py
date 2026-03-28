import sys
sys.path.insert(0, '..')

import torch
import numpy as np
from env.bulls_cows_env import generate_all_candidates, filter_candidates
from utils.encoding import encode_state, get_state_size
from models.dqn_model import DQN
import torch.nn as nn
import torch.optim as optim

def entropy(candidates):
    """Calculate entropy of candidate distribution."""
    if not candidates:
        return 0
    return np.log(len(candidates))

def information_gain(candidates, guess, num_digits):
    """Calculate expected information gain from making a guess."""
    if not candidates:
        return 0
    
    possible_feedbacks = {}
    for candidate in candidates:
        bulls = sum(1 for i in range(num_digits) if candidate[i] == guess[i])
        cows = sum(1 for i in range(num_digits) if candidate[i] in guess and candidate[i] != guess[i])
        key = (bulls, cows)
        if key not in possible_feedbacks:
            possible_feedbacks[key] = 0
        possible_feedbacks[key] += 1
    
    total = len(candidates)
    expected_entropy = 0
    for count in possible_feedbacks.values():
        prob = count / total
        if prob > 0:
            subset_size = count
            expected_entropy += prob * np.log(max(1, subset_size))
    
    return entropy(candidates) - expected_entropy

def generate_training_data(num_digits, num_samples=5000):
    """Generate training data of (state, best_guess_index) pairs."""
    all_candidates = generate_all_candidates(num_digits)
    data = []
    
    for _ in range(num_samples):
        num_secret = np.random.randint(0, len(all_candidates))
        secret = all_candidates[num_secret]
        candidates = all_candidates.copy()
        
        step = 0
        while len(candidates) > 1 and step < 10:
            state_candidates = candidates[:100] if len(candidates) <= 100 else np.random.choice(candidates, 100, replace=False).tolist()
            
            best_gain = -1
            best_idx = 0
            for idx, guess in enumerate(state_candidates):
                gain = information_gain(candidates, guess, num_digits)
                if gain > best_gain:
                    best_gain = gain
                    best_idx = idx
            
            bulls = sum(1 for i in range(num_digits) if secret[i] == state_candidates[best_idx][i])
            cows = sum(1 for i in range(num_digits) if secret[i] in state_candidates[best_idx] and secret[i] != state_candidates[best_idx][i])
            
            candidates = filter_candidates(candidates, state_candidates[best_idx], bulls, cows)
            
            state = encode_state([], state_candidates[best_idx] if step == 0 else state_candidates[best_idx], bulls, cows, step, num_digits)
            data.append((state, best_idx))
            
            step += 1
    
    return data

def supervised_pretrain(num_digits=2, epochs=5):
    state_size = get_state_size(num_digits)
    network = DQN(state_size, action_size=100)
    optimizer = optim.Adam(network.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    
    print(f"Generating {5000} training samples...")
    data = generate_training_data(num_digits, num_samples=5000)
    
    print(f"Training network with supervised learning ({epochs} epochs)...")
    for epoch in range(epochs):
        total_loss = 0
        correct = 0
        for state, best_idx in data:
            state_tensor = torch.tensor([state], dtype=torch.float32)
            target = torch.tensor([best_idx], dtype=torch.long)
            
            q_values = network(state_tensor)
            loss = loss_fn(q_values, target)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            pred_idx = q_values.argmax(1).item()
            if pred_idx == best_idx:
                correct += 1
        
        acc = correct / len(data) * 100
        avg_loss = total_loss / len(data)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {avg_loss:.4f} | Accuracy: {acc:.1f}%")
    
    return network

if __name__ == "__main__":
    print("="*60)
    print("Supervised Pre-training for 2-Digit")
    print("="*60)
    net = supervised_pretrain(num_digits=2, epochs=3)
    torch.save(net.state_dict(), '../models/pretrain_2digit.pt')
    print("Saved to models/pretrain_2digit.pt\n")
