"""
models/digit_agent.py
Optimized DQN Agent for digit-level 4-digit training.

Key improvements:
  - Digit-level outputs (40 instead of 5040)
  - Strong action masking
  - Optimized epsilon decay
  - Frequent checkpoints
"""
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import namedtuple

from models.dqn_digit_model import DuelingDigitDQN
from models.replay_buffer import PrioritizedReplayBuffer

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))


class DigitDQNAgent:
    """Optimized agent for digit-level DQN training."""
    
    def __init__(
        self,
        state_size: int,
        num_digits: int = 4,
        lr: float = 1e-3,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.1,
        epsilon_decay: float = 0.9997,
        batch_size: int = 128,
        target_update: int = 500,
        buffer_capacity: int = 100_000,
        hidden: int = 512,
        device: str = None,
    ):
        self.state_size = state_size
        self.num_digits = num_digits
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.train_step = 0

        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

        # Networks
        self.online = DuelingDigitDQN(state_size, num_digits, hidden).to(self.device)
        self.target = DuelingDigitDQN(state_size, num_digits, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        # Optimizer with proper learning rate
        self.optimizer = optim.Adam(self.online.parameters(), lr=lr, eps=1e-5)
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=100_000, eta_min=lr * 0.01
        )
        
        # Loss function
        self.loss_fn = nn.SmoothL1Loss(reduction='none', beta=1.0)
        
        # Memory
        self.memory = PrioritizedReplayBuffer(buffer_capacity)
        
        print(f"[OK] Agent initialized on {self.device}", flush=True)
        print(f"   Model params: {sum(p.numel() for p in self.online.parameters()):,}", flush=True)

    # ====================================================================
    # Action Selection with Masking
    # ====================================================================
    
    def select_action(self, state: list, used_actions: set) -> str:
        """
        Select action using epsilon-greedy + action masking.
        
        Args:
            state: state vector
            used_actions: set of already-used action strings
        
        Returns:
            action_str: e.g., "1234"
        """
        if random.random() < self.epsilon:
            # Explore: random valid action
            action_str = self._get_random_valid_action(used_actions)
        else:
            # Exploit: use network
            q_logits = self._get_q_logits(state)  # (num_digits, 10)
            action_str = self._select_best_action(q_logits, used_actions)
        
        return action_str

    def _get_random_valid_action(self, used_actions: set) -> str:
        """Get a random VALID unused 4-digit number (all digits unique)."""
        import random as rnd
        while True:
            # Generate 4 unique random digits
            digits = list(range(10))
            rnd.shuffle(digits)
            action_str = ''.join(str(d) for d in digits[:self.num_digits])
            
            if action_str not in used_actions:
                return action_str

    def _get_q_logits(self, state: list) -> torch.Tensor:
        """Get Q-logits from network."""
        t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            # Returns: (1, num_digits, 10)
            return self.online(t).squeeze(0)  # (num_digits, 10)

    def _select_best_action(self, q_logits: torch.Tensor, used_actions: set) -> str:
        """
        Select best VALID action by:
          1. Taking argmax per digit
          2. Checking if valid (all unique digits + not used)
          3. If invalid, try random
        """
        # Get top candidates per digit
        digits = []
        for pos_logits in q_logits:
            digit = torch.argmax(pos_logits).item()
            digits.append(str(digit))
        
        action_str = ''.join(digits)
        
        # Check if valid (all unique digits required for Bulls & Cows)
        if len(set(action_str)) == self.num_digits and action_str not in used_actions:
            return action_str
        
        # If not valid, try random
        return self._get_random_valid_action(used_actions)

    # ====================================================================
    # Training
    # ====================================================================
    
    def remember(self, state, action, reward, next_state, done):
        """Store transition in memory."""
        self.memory.push(state, action, float(reward), next_state, float(done))

    def train_step_fn(self) -> float:
        """Perform one training step. Returns loss."""
        if len(self.memory) < self.batch_size:
            return None

        # Sample batch
        transitions, indices, weights = self.memory.sample(self.batch_size, beta=0.4)

        states = torch.FloatTensor([t.state for t in transitions]).to(self.device)
        actions = [t.action for t in transitions]  # strings
        rewards = torch.FloatTensor([t.reward for t in transitions]).to(self.device)
        next_states = torch.FloatTensor([t.next_state for t in transitions]).to(self.device)
        dones = torch.FloatTensor([t.done for t in transitions]).to(self.device)
        weights_t = torch.FloatTensor(weights).to(self.device)

        # Get current Q-values
        q_online = self.online(states)  # (B, num_digits, 10)
        
        # Convert actions (strings) to digit indices
        batch_size = len(transitions)
        q_pred = torch.zeros(batch_size).to(self.device)
        
        for i, action_str in enumerate(actions):
            # Sum Q-values for all digits in the action
            q_sum = 0
            for pos, digit_char in enumerate(action_str):
                digit = int(digit_char)
                q_sum += q_online[i, pos, digit]
            q_pred[i] = q_sum

        # Get target Q-values (Double DQN)
        with torch.no_grad():
            # Online network selects action
            q_next_online = self.online(next_states)  # (B, num_digits, 10)
            
            # Target network evaluates
            q_next_target = self.target(next_states)  # (B, num_digits, 10)
            
            # For each sample, get best next action from online
            best_next_actions = []
            for i in range(batch_size):
                digits = []
                for pos in range(self.num_digits):
                    best_digit = torch.argmax(q_next_online[i, pos]).item()
                    digits.append(best_digit)
                best_next_actions.append(digits)
            
            # Evaluate in target network
            q_target_sum = torch.zeros(batch_size).to(self.device)
            for i, best_digits in enumerate(best_next_actions):
                q_sum = 0
                for pos, digit in enumerate(best_digits):
                    q_sum += q_next_target[i, pos, digit]
                q_target_sum[i] = q_sum
            
            q_target = rewards + self.gamma * q_target_sum * (1.0 - dones)
            q_target = torch.clamp(q_target, -100, 100)

        # Compute loss
        td_error = (q_pred - q_target)
        
        # Smooth L1 loss for stability
        loss = self.loss_fn(q_pred, q_target)  # (batch_size,)
        weighted_loss = (loss * weights_t).mean()

        # Update priorities (use detached version)
        with torch.no_grad():
            td_error_detached = td_error.detach().cpu().numpy()
        self.memory.update_priorities(indices, td_error_detached)

        # Backward pass
        self.optimizer.zero_grad()
        weighted_loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        self.optimizer.step()
        self.scheduler.step()

        # Update target network
        self.train_step += 1
        if self.train_step % self.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())

        return weighted_loss.item()

    def decay_epsilon(self):
        """Decay exploration rate."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save(self, path: str):
        """Save model checkpoint."""
        torch.save({
            'online': self.online.state_dict(),
            'target': self.target.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'train_step': self.train_step,
        }, path)

    def load(self, path: str):
        """Load model checkpoint."""
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.online.load_state_dict(ckpt['online'])
        self.target.load_state_dict(ckpt['target'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.epsilon = ckpt['epsilon']
        self.train_step = ckpt['train_step']
