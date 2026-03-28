import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random

class DuelingDQN(nn.Module):
    def __init__(self, state_size, action_size):
        super(DuelingDQN, self).__init__()
        self.fc1 = nn.Linear(state_size, 256)
        self.fc2 = nn.Linear(256, 256)
        
        self.value_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )
        
        self.advantage_stream = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, action_size)
        )
        
    def forward(self, state):
        x = torch.relu(self.fc1(state))
        x = torch.relu(self.fc2(x))
        
        value = self.value_stream(x)
        advantages = self.advantage_stream(x)
        
        q_values = value + (advantages - advantages.mean(1, keepdim=True))
        return q_values

class ReplayBuffer:
    def __init__(self, maxlen=50000):
        self.buffer = deque(maxlen=maxlen)
    
    def add(self, state, action_idx, reward, next_state, done):
        self.buffer.append((state, action_idx, reward, next_state, done))
    
    def sample(self, batch_size):
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states = np.array([x[0] for x in batch])
        actions = np.array([x[1] for x in batch])
        rewards = np.array([x[2] for x in batch])
        next_states = np.array([x[3] for x in batch])
        dones = np.array([x[4] for x in batch])
        return states, actions, rewards, next_states, dones
    
    def __len__(self):
        return len(self.buffer)

class DQNAgent:
    def __init__(self, state_size, num_actions, learning_rate=0.001, gamma=0.95):
        self.state_size = state_size
        self.num_actions = num_actions
        self.learning_rate = learning_rate
        self.gamma = gamma
        
        self.device = torch.device('cpu')
        self.network = DuelingDQN(state_size, num_actions).to(self.device)
        self.target_network = DuelingDQN(state_size, num_actions).to(self.device)
        self.target_network.load_state_dict(self.network.state_dict())
        self.target_network.eval()
        
        self.optimizer = optim.Adam(self.network.parameters(), lr=learning_rate, weight_decay=1e-5)
        self.loss_fn = nn.MSELoss()
        
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9998
        
        self.replay_buffer = ReplayBuffer(maxlen=50000)
        self.update_count = 0
        
    def select_action(self, state, valid_indices, epsilon=None):
        if epsilon is None:
            epsilon = self.epsilon
        
        if np.random.random() < epsilon or len(valid_indices) == 0:
            return np.random.choice(valid_indices) if len(valid_indices) > 0 else 0
        
        state_tensor = torch.tensor([state], dtype=torch.float32).to(self.device)
        with torch.no_grad():
            q_values = self.network(state_tensor)[0]
        
        q_values_np = q_values.cpu().numpy()
        valid_q = [q_values_np[i] if i < len(q_values_np) else -float('inf') for i in valid_indices]
        return valid_indices[np.argmax(valid_q)]
    
    def train_batch(self, batch_size=64):
        if len(self.replay_buffer) < batch_size:
            return 0
        
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        states_tensor = torch.tensor(states, dtype=torch.float32).to(self.device)
        actions_tensor = torch.tensor(actions, dtype=torch.long).to(self.device)
        rewards_tensor = torch.tensor(rewards, dtype=torch.float32).to(self.device)
        next_states_tensor = torch.tensor(next_states, dtype=torch.float32).to(self.device)
        dones_tensor = torch.tensor(dones, dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            q_next_online = self.network(next_states_tensor)
            best_actions = q_next_online.argmax(1)
            q_next_target = self.target_network(next_states_tensor)
            max_q_next = q_next_target.gather(1, best_actions.unsqueeze(1)).squeeze(1)
            target_q = rewards_tensor + self.gamma * (1 - dones_tensor) * max_q_next
        
        q_pred = self.network(states_tensor).gather(1, actions_tensor.unsqueeze(1)).squeeze(1)
        loss = self.loss_fn(q_pred, target_q)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.network.parameters(), max_norm=1.0)
        self.optimizer.step()
        
        self.update_count += 1
        if self.update_count % 1000 == 0:
            self.update_target_network()
        
        return loss.item()
    
    def update_target_network(self):
        self.target_network.load_state_dict(self.network.state_dict())
    
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def save(self, path):
        torch.save(self.network.state_dict(), path)
    
    def load(self, path):
        self.network.load_state_dict(torch.load(path, map_location=self.device))
        self.target_network.load_state_dict(self.network.state_dict())
