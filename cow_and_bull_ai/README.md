# Bulls & Cows — Deep Q-Learning AI

Curriculum DQN that learns to play Bulls & Cows from scratch: 2-digit → 3-digit → 4-digit.

## Folder Structure

```
cow_and_bull_ai/
├── data/                    # Training logs, episode history JSON
├── env/
│   └── bulls_and_cows_env.py   # Game logic, state encoding, consistency tracking
├── models/
│   ├── dqn_model.py            # DQN + Dueling DQN architectures
│   ├── replay_buffer.py        # Uniform + Prioritized Experience Replay
│   └── agent.py                # DQN agent (Double DQN, PER, Adam, cosine LR)
├── utils/
│   ├── encoding.py             # One-hot state encoding
│   ├── reward.py               # Shaped reward functions
│   └── action_utils.py         # ε-greedy, action masking, consistency-aware selection
├── train/
│   └── train_dqn.py            # Curriculum training loop
├── test/
│   └── test_dqn.py             # Evaluation + prediction trace
├── results/
│   └── plot_results.py         # Training curve plots
└── main.py                     # Entry point
```

## Quick Start

```bash
pip install torch numpy matplotlib

# Full curriculum: 2-digit → 3-digit → 4-digit
python main.py train

# Single phase
python main.py train 2

# Evaluate trained models
python main.py test

# Watch AI predict step by step
python main.py trace 4

# Plot training curves
python main.py plot
```

## Key Design Decisions

| Component | Choice | Why |
|---|---|---|
| Network | Dueling DQN | Separates state value from action advantage — better for large action spaces |
| Training | Double DQN | Online net selects action, target net evaluates — reduces Q overestimation |
| Replay | Prioritized (PER) | High-TD-error transitions sampled more → faster learning |
| Action selection | Consistency-aware ε-greedy | Only considers logically possible guesses → huge search space reduction |
| Optimizer | Adam | Adaptive per-weight lr + momentum — handles noisy RL gradients |
| LR schedule | Cosine annealing | Smooth lr decay for fine-tuning late in training |
| Loss | Huber (SmoothL1) | Robust to reward outliers vs MSE |
| Curriculum | 2 → 3 → 4 digit | Builds intuition on small action space before scaling up |

## Reward Design

| Condition | Reward |
|---|---|
| Win (step 1) | 100 + efficiency bonus |
| Win (later) | 100 + decaying bonus |
| Bull | +6 |
| Cow | +2 |
| Zero info | -3 |
| Step cost | -0.5 |
