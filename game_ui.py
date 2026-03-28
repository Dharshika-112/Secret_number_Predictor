import streamlit as st
import torch
from pathlib import Path

# ============================================================================
# GAME CLASS (Standalone - no imports needed)
# ============================================================================

class Game:
    def __init__(self, num_digits=2, secret=None):
        from itertools import permutations
        self.num_digits = num_digits
        self.msteps = 2 if num_digits == 2 else (3 if num_digits == 3 else 4)
        
        # Generate all possible actions
        digits = list(range(10))
        self.action_space = [''.join(map(str, p)) for p in permutations(digits, num_digits)]
        self.n_actions = len(self.action_space)
        
        # Set secret
        if secret:
            if not isinstance(secret, str) or not secret.isdigit() or len(secret) != num_digits:
                raise ValueError(f"Invalid secret: must be {num_digits} digits")
            if len(set(secret)) != num_digits:
                raise ValueError(f"Digits must be unique")
            self.secret = secret
        else:
            import random
            self.secret = ''.join(map(str, random.sample(range(10), num_digits)))
        
        self.guesses = []
        self.step_count = 0
    
    @property
    def state_size(self):
        return self.msteps * 13
    
    def get_feedback(self, guess):
        """Return (bulls, cows) for a guess"""
        bulls = sum(g == s for g, s in zip(guess, self.secret))
        cows = sum(g in self.secret for g in guess) - bulls
        return bulls, cows
    
    def make_guess(self, guess):
        """Make a guess and get feedback"""
        if guess in [g for g, _, _ in self.guesses]:
            return None  # Already guessed
        
        bulls, cows = self.get_feedback(guess)
        self.guesses.append((guess, bulls, cows))
        self.step_count += 1
        
        won = (bulls == self.num_digits)
        return {'guess': guess, 'bulls': bulls, 'cows': cows, 'won': won}
    
    def consistent_actions(self):
        """Get all actions consistent with previous feedback"""
        consistent = set(range(self.n_actions))
        
        for guess, bulls, cows in self.guesses:
            still_valid = []
            for action_idx in consistent:
                candidate = self.action_space[action_idx]
                b = sum(g == c for g, c in zip(guess, candidate))
                c = sum(g in candidate for g in guess) - b
                if b == bulls and c == cows:
                    still_valid.append(action_idx)
            consistent = set(still_valid)
        
        return consistent
    
    def used_actions(self):
        """Get indices of already guessed numbers"""
        return {self.action_space.index(guess) for guess, _, _ in self.guesses}


# ============================================================================
# NEURAL NETWORK (Simple DQN)
# ============================================================================

class Net(torch.nn.Module):
    def __init__(self, state_size, hidden_size, n_actions):
        super().__init__()
        self.fc1 = torch.nn.Linear(state_size, hidden_size)
        self.fc2 = torch.nn.Linear(hidden_size, hidden_size // 2)
        self.fc3 = torch.nn.Linear(hidden_size // 2, n_actions)
    
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        return self.fc3(x)


# ============================================================================
# AGENT
# ============================================================================

class Agent:
    def __init__(self, state_size, n_actions, model_path=None):
        self.state_size = state_size
        self.n_actions = n_actions
        self.net = Net(state_size, 512, n_actions)
        self.device = torch.device('cpu')
        self.net.to(self.device)
        
        if model_path and Path(model_path).exists():
            try:
                self.net.load_state_dict(torch.load(model_path, map_location=self.device))
            except:
                pass
        
        self.net.eval()
    
    def get_action(self, game, used_actions, consistent_actions):
        """Select next action (exploit only, no exploration)"""
        candidates = list((consistent_actions - used_actions) or (set(range(self.n_actions)) - used_actions))
        if not candidates:
            candidates = list(range(self.n_actions))
        
        # Get Q-values for candidates
        with torch.no_grad():
            state = self._encode_state(game)
            q_values = self.net(state)
        
        # Pick action with highest Q-value among candidates
        q_candidates = [(idx, q_values[0, idx].item()) for idx in candidates]
        best_idx, _ = max(q_candidates, key=lambda x: x[1])
        return game.action_space[best_idx]
    
    def _encode_state(self, game):
        """Encode game state to tensor"""
        import numpy as np
        
        msteps = game.msteps
        state = np.zeros(msteps * 13)
        
        for i, (guess, bulls, cows) in enumerate(game.guesses[-msteps:]):
            idx = i * 13
            # Guess digits (10 positions)
            for j, digit in enumerate(guess):
                state[idx + int(digit)] = 1.0
            # Bulls and cows (2 positions)
            state[idx + 10] = bulls / msteps
            state[idx + 11] = cows / msteps
            # Number of guesses so far (1 position)
            state[idx + 12] = len(game.guesses) / 10
        
        return torch.tensor(state[:game.state_size], dtype=torch.float32, device='cpu').unsqueeze(0)


# ============================================================================
# STREAMLIT UI
# ============================================================================

def init_session():
    """Initialize session state"""
    if 'game' not in st.session_state:
        st.session_state.game = None
    if 'agent' not in st.session_state:
        st.session_state.agent = None
    if 'guessing' not in st.session_state:
        st.session_state.guessing = False
    if 'game_done' not in st.session_state:
        st.session_state.game_done = False
    if 'num_digits' not in st.session_state:
        st.session_state.num_digits = 2


def load_model(num_digits):
    """Load the trained model"""
    model_names = [
        f"cow_and_bull_ai/results/best_{num_digits}d.pt",
        f"cow_and_bull_ai/results/best_{num_digits}digit.pt",
        f"cow_and_bull_ai/results/final_{num_digits}digit.pt",
        f"results/best_{num_digits}d.pt",
    ]
    
    for model_name in model_names:
        if Path(model_name).exists():
            return model_name
    return None


def start_game(num_digits, secret):
    """Initialize a new game"""
    st.session_state.game = Game(num_digits, secret)
    
    # Load agent
    model_path = load_model(num_digits)
    if model_path:
        st.session_state.agent = Agent(
            state_size=st.session_state.game.state_size,
            n_actions=st.session_state.game.n_actions,
            model_path=model_path
        )
    
    st.session_state.guessing = True
    st.session_state.game_done = False


def main():
    st.set_page_config(page_title="Secret Number Predictor", layout="centered")
    
    # Title & Header
    st.markdown("# 🔮 Secret Number Predictor")
    st.markdown("**Can the AI guess your secret number in ≤4 steps?** (or at least ≤5)")
    st.divider()
    
    init_session()
    
    # SECTION 1: Setup
    if not st.session_state.guessing:
        st.subheader("🎮 Game Setup")
        
        num_digits = st.select_slider(
            "How many digits?",
            options=[2, 3, 4],
            value=st.session_state.num_digits
        )
        st.session_state.num_digits = num_digits
        
        st.markdown(f"**Set your secret {num_digits}-digit number** (all digits must be different)")
        
        secret_input = st.text_input(
            "Enter your secret number",
            value="",
            placeholder=f"Example: {num_digits * '1'}" if num_digits == 1 else f"Example: 56" if num_digits == 2 else "Example: 567",
            max_chars=num_digits
        )
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🚀 Start Game", use_container_width=True, type="primary"):
                if not secret_input:
                    st.error("❌ Please enter a number!")
                else:
                    try:
                        start_game(num_digits, secret_input)
                        st.rerun()
                    except ValueError as e:
                        st.error(f"❌ Invalid input: {e}")
        
        with col2:
            if st.button("🎲 Random number", use_container_width=True):
                start_game(num_digits, None)
                st.rerun()
        
        # Show instructions
        st.info(
            "💡 **How it works:**\n"
            "1. You choose a secret number (all digits must be different)\n"
            "2. The AI makes intelligent guesses\n"
            "3. You provide feedback on correctness\n"
            "4. AI learns and figures out your number in minimal steps"
        )
    
    # SECTION 2: Game in Progress
    else:
        game = st.session_state.game
        agent = st.session_state.agent
        
        # Header
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Secret", game.secret)
        with col2:
            st.metric("Step", game.step_count, f"/{5 if game.num_digits == 2 else 10}")
        with col3:
            status = "🎯 WON!" if st.session_state.game_done and game.step_count <= 4 else \
                     "✓ WON" if st.session_state.game_done else \
                     f"🔄 Guessing ({game.step_count})"
            st.metric("Status", status)
        
        st.divider()
        
        # Show guess history
        if game.guesses:
            st.subheader("📝 Guess History")
            
            for i, (guess, bulls, cows) in enumerate(game.guesses, 1):
                col1, col2, col3, col4 = st.columns([1, 1.5, 1.5, 1.5])
                
                with col1:
                    st.write(f"**{i}**")
                
                with col2:
                    st.write(f"`{guess}`")
                
                with col3:
                    correct_pos = f"✓ {bulls}" if bulls > 0 else "✗"
                    st.write(f"Position: {correct_pos}")
                
                with col4:
                    correct_digit = f"✓ {cows}" if cows > 0 else "✗"
                    st.write(f"Digit: {correct_digit}")
        else:
            st.write("No guesses yet. Click 'AI Makes Guess' to start!")
        
        st.divider()
        
        # Game controls
        if not st.session_state.game_done:
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🤖 AI Makes Guess", use_container_width=True, type="primary"):
                    if agent:
                        used = game.used_actions()
                        consistent = game.consistent_actions()
                        guess = agent.get_action(game, used, consistent)
                    else:
                        # Fallback: random guess from consistent actions
                        import random
                        consistent = game.consistent_actions()
                        used = game.used_actions()
                        candidates = list((consistent - used) or (set(range(game.n_actions)) - used))
                        guess = game.action_space[random.choice(candidates)]
                    
                    result = game.make_guess(guess)
                    
                    if result['won']:
                        st.session_state.game_done = True
                    
                    st.rerun()
            
            with col2:
                if st.button("🔄 New Game", use_container_width=True):
                    st.session_state.guessing = False
                    st.session_state.game = None
                    st.rerun()
            
            # Success/Failure messages
            if game.step_count >= 10:
                st.error(f"❌ **AI Failed!** Couldn't find the number in 10 steps.\nThe secret was: `{game.secret}`")
                st.session_state.game_done = True
        
        # Game finished
        else:
            st.divider()
            
            if game.step_count <= 4:
                st.success(f"🎉 **Excellent!** AI found it in **{game.step_count}** step(s)!" )
                st.balloons()
            elif game.step_count <= 5:
                st.success(f"✅ **Good!** AI found it in **{game.step_count}** step(s)!")
            else:
                st.warning(f"⏱️ AI took **{game.step_count}** step(s) to find the answer.")
            
            col1, col2 = st.columns(2)
            with col1:
                if st.button("🔄 New Game", use_container_width=True, type="primary"):
                    st.session_state.guessing = False
                    st.session_state.game = None
                    st.rerun()


if __name__ == "__main__":
    main()
