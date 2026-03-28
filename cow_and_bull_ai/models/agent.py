"""
models/agent.py
DQN Agent — ties together:
  - Dueling Double DQN (online + target network)
  - Consistency-aware ε-greedy action selection
  - Prioritized Experience Replay
  - Adam optimizer + cosine LR annealing
  - Gradient clipping
"""
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from cow_and_bull_ai.models.dqn_model import DuelingDQN
from cow_and_bull_ai.models.replay_buffer import PrioritizedReplayBuffer
from cow_and_bull_ai.utils.action_utils import consistency_aware_selection
from cow_and_bull_ai.utils.solver import minimax_guess


class DQNAgent:
    def __init__(
        self,
        state_size: int,
        n_actions: int,
        lr: float            = 5e-4,
        gamma: float         = 0.99,
        epsilon: float       = 1.0,
        epsilon_min: float   = 0.02,
        epsilon_decay: float = 0.9995,
        batch_size: int      = 128,
        target_update: int   = 200,
        buffer_capacity: int = 50_000,
        hidden: int          = 512,
        device: str          = None,
    ):
        self.n_actions     = n_actions
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.batch_size    = batch_size
        self.target_update = target_update
        self.train_step    = 0
        self.beta          = 0.4
        self.beta_max      = 1.0
        self.beta_inc      = 5e-5

        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))

        # Online net (trained every step) + Target net (updated periodically)
        self.online = DuelingDQN(state_size, n_actions, hidden).to(self.device)
        self.target = DuelingDQN(state_size, n_actions, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        # Adam: adaptive lr + momentum — handles noisy RL gradients well
        self.optimizer = optim.Adam(self.online.parameters(), lr=lr, eps=1e-5)
        # Cosine annealing: gradually reduces lr for fine-tuning late in training
        self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=120_000, eta_min=lr * 0.001  # Adjusted for 120k episodes
        )
        # Huber loss: less sensitive to outlier rewards than MSE
        self.loss_fn = nn.SmoothL1Loss(reduction='none', beta=1.0)
        
        # L2 regularization strength for better generalization
        self.l2_lambda = 1e-5

        self.memory = PrioritizedReplayBuffer(buffer_capacity)

    # ------------------------------------------------------------------ #
    #  Action selection
    # ------------------------------------------------------------------ #
    def select_action(
        self,
        state: list,
        used_actions: set,
        consistent_actions: set = None,
        *,
        action_space: list[str] | None = None,
        use_solver: bool = False,
    ) -> int:
        consistent = consistent_actions or set()
        if use_solver and action_space is not None and len(action_space) <= 720 and len(consistent) >= 2:
            # Fast minimax solver for 2/3-digit curriculum.
            # (Not used for 4-digit because N=5040 makes full minimax expensive.)
            consistent_idx = np.array(sorted(consistent), dtype=np.int32)
            return minimax_guess(action_space, consistent_idx, used_actions, candidate_limit=240)

        q_values = self._get_q_values(state)
        return consistency_aware_selection(q_values, used_actions, consistent, self.epsilon, action_space=action_space)

    def _get_q_values(self, state: list) -> np.ndarray:
        t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        with torch.no_grad():
            return self.online(t).squeeze(0).cpu().numpy()

    # ------------------------------------------------------------------ #
    #  Memory
    # ------------------------------------------------------------------ #
    def remember(self, state, action, reward, next_state, done):
        self.memory.push(state, action, float(reward), next_state, float(done))

    # ------------------------------------------------------------------ #
    #  Training step — Double DQN + PER
    # ------------------------------------------------------------------ #
    def train_step_fn(self):
        if len(self.memory) < self.batch_size:
            return None

        self.beta = min(self.beta_max, self.beta + self.beta_inc)
        transitions, indices, weights = self.memory.sample(self.batch_size, self.beta)

        states      = torch.FloatTensor([t.state      for t in transitions]).to(self.device)
        actions     = torch.LongTensor( [t.action     for t in transitions]).to(self.device)
        rewards     = torch.FloatTensor([t.reward     for t in transitions]).to(self.device)
        next_states = torch.FloatTensor([t.next_state for t in transitions]).to(self.device)
        dones       = torch.FloatTensor([t.done       for t in transitions]).to(self.device)
        weights_t   = torch.FloatTensor(weights).to(self.device)

        # Predicted Q for the actions actually taken
        q_pred = self.online(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Double DQN target with clipping for stability:
        #   online net selects the best next action
        #   target net evaluates it → reduces overestimation bias
        with torch.no_grad():
            next_acts = self.online(next_states).argmax(1)
            next_q    = self.target(next_states).gather(1, next_acts.unsqueeze(1)).squeeze(1)
            # Clip target Q-values for stability (reduces large Q spikes)
            next_q = torch.clamp(next_q, -100, 100)
            q_target = rewards + self.gamma * next_q * (1.0 - dones)
            # Clip final target for numerical stability
            q_target = torch.clamp(q_target, -100, 100)

        # Update priorities in PER buffer using clipped TD errors
        td_errors = (q_pred.detach() - q_target.detach()).cpu().numpy()
        self.memory.update_priorities(indices, td_errors)

        # Weighted Huber loss (IS weights correct for PER sampling bias)
        base_loss = self.loss_fn(q_pred, q_target) * weights_t
        loss = base_loss.mean()
        
        # Add L2 regularization to reduce overfitting and improve convergence
        l2_reg = sum(torch.norm(p) for p in self.online.parameters())
        total_loss = loss + self.l2_lambda * l2_reg

        self.optimizer.zero_grad()
        total_loss.backward()
        # Enhanced gradient clipping: norm clipping + value clipping
        nn.utils.clip_grad_norm_(self.online.parameters(), max_norm=10.0)
        for param in self.online.parameters():
            if param.grad is not None:
                param.grad.clamp_(-1.0, 1.0)  # Value clipping for stability
        self.optimizer.step()
        self.scheduler.step()

        self.train_step += 1
        if self.train_step % self.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())

        return loss.item()

    # ------------------------------------------------------------------ #
    def decay_epsilon(self):
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ------------------------------------------------------------------ #
    def save(self, path: str):
        torch.save({
            'online':     self.online.state_dict(),
            'target':     self.target.state_dict(),
            'optimizer':  self.optimizer.state_dict(),
            'epsilon':    self.epsilon,
            'train_step': self.train_step,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.online.load_state_dict(ckpt['online'])
        self.target.load_state_dict(ckpt['target'])
        self.optimizer.load_state_dict(ckpt['optimizer'])
        self.epsilon    = ckpt['epsilon']
        self.train_step = ckpt['train_step']
