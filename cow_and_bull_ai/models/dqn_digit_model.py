"""
models/dqn_digit_model.py
Digit-Level DQN for 4-Digit Bulls & Cows

Why digit-level?
  - 5040 outputs → too complex, slow learning
  - 40 outputs (4 positions × 10 digits) → efficient, fast learning
  - Softmax per position → valid digit selection per position

Architecture:
  Input: state vector (guess history + feedback)
  Shared features: (Linear → ReLU) × 3
  Output: 4 separate heads, each with 10 outputs (softmax)
  Result: probability distribution over digits for each position
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DigitLevelDQN(nn.Module):
    """
    Digit-level DQN: Output digit probabilities for each position.
    Much more efficient than 5040-output approach.
    """
    def __init__(self, input_size: int, num_digits: int = 4, hidden: int = 512):
        super().__init__()
        self.num_digits = num_digits
        self.num_possible_digits = 10  # 0-9

        # Shared feature extractor
        self.feature = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.ReLU(),
        )

        # Position-specific heads: one for each digit position
        self.position_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden // 2, 128),
                nn.ReLU(),
                nn.Linear(128, self.num_possible_digits)
            )
            for _ in range(num_digits)
        ])

        self._init()

    def _init(self):
        """Orthogonal initialization for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: (B, input_size)
        
        Returns:
            logits: (B, num_digits, num_possible_digits) — raw scores per digit
        """
        feat = self.feature(x)  # (B, hidden // 2)
        
        # Get logits for each position
        all_logits = []
        for head in self.position_heads:
            logits = head(feat)  # (B, 10)
            all_logits.append(logits)
        
        # Stack: (B, num_digits, 10)
        return torch.stack(all_logits, dim=1)

    def get_action(self, logits: torch.Tensor, temperature: float = 1.0) -> int:
        """
        Convert logits to a 4-digit number action.
        
        Args:
            logits: (num_digits, 10) — logits for one sample
            temperature: softmax temperature
        
        Returns:
            action_idx: integer representing the 4-digit number (0-5039)
        """
        # Apply softmax per position
        probs = F.softmax(logits / temperature, dim=1)  # (4, 10)
        
        # Sample or take argmax
        digits = []
        for pos_prob in probs:
            digit = torch.argmax(pos_prob).item()
            digits.append(str(digit))
        
        # Convert to number string then to index
        number_str = ''.join(digits)
        # Return the action index (for now, we'll convert back)
        return number_str


class DuelingDigitDQN(nn.Module):
    """
    Dueling Digit-Level DQN: separates value and advantage streams.
    Better for learning when many actions have similar value.
    """
    def __init__(self, input_size: int, num_digits: int = 4, hidden: int = 512):
        super().__init__()
        self.num_digits = num_digits
        self.num_possible_digits = 10

        # Shared feature extractor
        self.feature = nn.Sequential(
            nn.Linear(input_size, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.ReLU(),
        )

        # Value stream: V(s) - how good is this state?
        self.value = nn.Sequential(
            nn.Linear(hidden // 2, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

        # Advantage streams: one per position
        self.advantage_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden // 2, 128),
                nn.ReLU(),
                nn.Linear(128, self.num_possible_digits)
            )
            for _ in range(num_digits)
        ])

        self._init()

    def _init(self):
        """Orthogonal initialization."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with dueling architecture.
        
        Returns:
            Q-values: (B, num_digits, 10)
        """
        feat = self.feature(x)  # (B, hidden // 2)
        
        # Value stream
        v = self.value(feat)  # (B, 1)
        
        # Advantage streams
        all_advantages = []
        for head in self.advantage_heads:
            adv = head(feat)  # (B, 10)
            all_advantages.append(adv)
        
        # Stack advantages: (B, num_digits, 10)
        advantages = torch.stack(all_advantages, dim=1)
        
        # Q(s,a) = V(s) + (A(s,a) - mean(A(s,a)))
        q_values = v.unsqueeze(1) + (advantages - advantages.mean(dim=2, keepdim=True))
        
        return q_values
