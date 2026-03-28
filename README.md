# 🔮 Secret Number Predictor

An intelligent AI system that uses Deep Q-Learning to guess your secret numbers with remarkable accuracy. Watch as the AI learns to predict your number in **≤4 steps** (or at most ≤5 steps) through interactive feedback.

## ✨ Features

- **Interactive Web UI** - Beautiful Streamlit interface to play against the AI
- **Smart AI Prediction** - Uses Deep Q-Learning (DQN) for intelligent guessing
- **Curriculum Learning** - Trains progressively from 2-digit to 3-digit to 4-digit numbers
- **Real-time Feedback** - Shows feedback on correct digits and positions
- **Multiple Game Modes** - Support for 2, 3, and 4-digit secret numbers
- **Model Persistence** - Pre-trained models available for immediate play

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip (Python package manager)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/secret-number-predictor.git
cd secret-number-predictor

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Run the Game

```bash
streamlit run game_ui.py
```

Then open your browser to `http://localhost:8501`

## 🎮 How to Play

1. **Choose difficulty**: Select 2, 3, or 4 digits
2. **Set your secret**: Enter a number with all unique digits (e.g., `567`)
3. **Let AI guess**: Click "🤖 AI Makes Guess"
4. **Provide feedback**: The game shows how many digits are correct
5. **Win condition**: AI finds your number in ≤4 steps (excellent) or ≤5 steps (good)

## 🧠 How the AI Works

### Architecture
- **Neural Network**: 3-layer fully connected network
  - Input layer: State representation (game history)
  - Hidden layers: 512 → 256 neurons
  - Output layer: Action values for all possible guesses

- **Learning Algorithm**: Deep Q-Learning with Experience Replay
  - **Loss Function**: Smooth L1 (Huber) Loss for stability
  - **Optimizer**: Adam with adaptive learning rates
  - **Exploration**: Epsilon-greedy with exponential decay

### Training Process
1. **2-digit warm-up** (~5,000 episodes)
   - Learns basic number deduction
   - Achieves 90%+ accuracy

2. **3-digit training** (~50,000 episodes)
   - Weights transferred from 2-digit model
   - Learns 3-digit strategy
   - Target: 90%+ accuracy in ≤3 guesses

3. **4-digit training** (~100,000 episodes)
   - Progressive curriculum learning
   - Highest difficulty level

### Reward Function
The AI is rewarded based on:
- **Win Bonus**: +300 for winning on step 1, degrades to +80 by step 3
- **Information Gain**: Reward proportional to hypothesis space reduction
- **Progress Signal**: +30 for each new correct digit found
- **Guess Quality**: +20 for bulls in guess, +5 for cows
- **Penalties**: -20 for zero-info guesses, -2 per step taken

This multi-component reward design drives the AI to find numbers efficiently.

## 📁 Project Structure

```
secret-number-predictor/
├── game_ui.py                          # Main Streamlit UI app
├── train_reward_optimized.py           # Training script with curriculum learning
├── verify_predictions.py               # Testing and evaluation framework
├── README.md                           # This file
├── requirements.txt                    # Python dependencies
├── HOW_TO_VERIFY.py                    # Testing guide and metrics
├── TEST_QUICK_REFERENCE.py             # Quick reference for testing
├── REWARD_DESIGN_GUIDE.py              # Detailed reward logic explanation
├── TRAINING_SYSTEM_SUMMARY.py          # System architecture documentation
├── ALGORITHM_VERIFICATION.md           # Technical algorithm details
│
└── cow_and_bull_ai/
    ├── __init__.py
    ├── env/                            # Game environments
    │   ├── bulls_and_cows_env.py      # 2-digit game environment
    │   ├── bulls_cows_env.py          # Alternative environment
    │   └── hybrid_env.py              # Multi-digit environment
    │
    ├── models/                         # Neural network models
    │   ├── agent.py                   # DQN Agent class
    │   ├── digit_agent.py             # Digit-specific agent
    │   ├── dqn_model.py               # Q-Network architecture
    │   ├── replay_buffer.py           # Experience replay
    │   └── __pycache__/
    │
    ├── utils/                          # Utility functions
    │   ├── action_utils.py            # Action generation and management
    │   ├── encoding.py                # State encoding/decoding
    │   ├── reward.py                  # Reward calculation
    │   ├── hybrid_policy.py           # Multi-digit policy
    │   └── solver.py                  # Game solver utilities
    │
    ├── train/                          # Training scripts
    │   ├── main.py                    # Main training entry point
    │   ├── train_dqn.py               # DQN training logic
    │   ├── train_curriculum_optimized.py # Curriculum learning
    │   └── train_hybrid.py            # Multi-digit training
    │
    ├── test/                           # Test suite
    │   ├── test_dqn.py               # Unit tests
    │   └── test_hybrid.py            # Integration tests
    │
    ├── data/                           # Training data and logs
    │   ├── curriculum_summary.json    # Training progress
    │   └── history_*.json             # Game histories
    │
    ├── results/                        # Trained models
    │   ├── best_2d.pt                # Optimal 2-digit model
    │   ├── best_3d.pt                # Optimal 3-digit model
    │   └── best_4d.pt                # Optimal 4-digit model
    │
    └── __pycache__/
```

## 🔧 Training Your Own Model

To train a brand new model or fine-tune existing ones:

```bash
# Train from scratch (2D → 3D → 4D curriculum)
python train_reward_optimized.py

# This will:
# 1. Train 2-digit model (5,000 episodes, ~5 minutes)
# 2. Transfer weights and train 3-digit (50,000 episodes, ~200 minutes)
# 3. Save best model to cow_and_bull_ai/results/best_3d.pt
```

### Training Configuration
Edit `train_reward_optimized.py` to adjust:
- `num_episodes`: Total training iterations
- `batch_size`: Experience batch size (default: 32)
- `learning_rate`: Model learning rate (default: 0.001)
- `epsilon_start/end`: Exploration decay range
- `curriculum_2d_episodes`: 2-digit warm-up iterations

## 📊 Evaluating Performance

### Quick Test (3 example games)
```bash
python verify_predictions.py 1
```

### Test Accuracy (100 random games)
```bash
python verify_predictions.py 2
```

### Comprehensive Evaluation (500 games)
```bash
python verify_predictions.py 3
```

### Final Evaluation (2000 games - definitive)
```bash
python verify_predictions.py 4
```

### Understanding Results

**Target Metrics:**
- **Wins in ≤3 guesses**: ≥90% (excellent)
- **Wins in ≤4 guesses**: ≥95% (very good)
- **Total win rate**: ≥70% (acceptable)

**Example Output:**
```
Total Wins:          70 (70.00%)
Wins in ≤3 guesses:  63 (63.00%)

Step Distribution:
  Step 1:    5 ( 5.00%)
  Step 2:   25 (25.00%)
  Step 3:   33 (33.00%)  ← These count toward "≤3"
  Step 4:   12 (12.00%)
  Step 5:    8 ( 8.00%)
  LOSS:     30 (30.00%)
```

## 🛠️ Troubleshooting

### "No module named streamlit"
```bash
pip install streamlit
```

### "No trained checkpoint found"
Train a model first:
```bash
python train_reward_optimized.py
```

### Low accuracy (< 50% in ≤3)
- Train for more episodes
- Check reward function in `train_reward_optimized.py`
- Verify curriculum learning is enabled
- Try different learning rates

### Model not loading
- Ensure checkpoint file exists in `cow_and_bull_ai/results/`
- Check file permissions
- Verify model architecture matches state_size

## 📈 Performance Targets

| Model | Digits | Target Accuracy | Avg Steps |
|-------|--------|-----------------|-----------|
| Trained | 2 | 90%+ in ≤3 | 2.5 |
| Trained | 3 | 90%+ in ≤3 | 3.2 |
| Trained | 4 | 85%+ in ≤3 | 3.8 |

## 🔬 Technical Details

### State Representation
- Fixed-size vector encoding game history
- Last M guesses (M = 2 for 2-digit, 3 for 3-digit, 4 for 4-digit)
- Each guess: one-hot digit encoding (10 dims) + bulls/cows feedback (2 dims) + step count (1 dim)
- Total state size: M × 13 dimensions

### Action Space
- All valid permutations of distinct digits
- 2-digit: 90 actions (10 × 9)
- 3-digit: 720 actions (10 × 9 × 8)
- 4-digit: 5,040 actions (10 × 9 × 8 × 7)

### Constraint Handling
- Consistency filtering: Only consider guesses consistent with previous feedback
- Fallback to random valid action if no consistent guess available
- Ensures all predictions are logically sound

## 📚 Educational Resources

- **REWARD_DESIGN_GUIDE.py**: Learn about multi-component reward systems
- **TRAINING_SYSTEM_SUMMARY.py**: Deep dive into architecture and parameters
- **HOW_TO_VERIFY.py**: Guide to testing and metrics interpretation
- **ALGORITHM_VERIFICATION.md**: Mathematical foundations

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- [ ] Alternative RL algorithms (Policy Gradient, Actor-Critic)
- [ ] Attention mechanisms for state encoding
- [ ] Meta-learning for few-shot number prediction
- [ ] Visualization of Q-value heatmaps
- [ ] REST API for remote predictions

## 📄 License

MIT License - See LICENSE file for details

## 👨‍💻 Author

Created as an exploration of Deep Q-Learning applied to constraint satisfaction problems.

## 🙋 Questions & Support

For issues, questions, or suggestions:
1. Check existing documentation files
2. Review training logs in `cow_and_bull_ai/data/`
3. Run test scripts to verify setup

---

**Happy guessing! Can you beat the AI's prediction speed?** 🚀
