"""Quick sanity check — runs before training to catch any wiring issues."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from env.bulls_and_cows_env import BullsAndCowsEnv, calculate_bulls_cows
from utils.encoding import one_hot_encode_guess, encode_state
from utils.reward import compute_reward
from utils.action_utils import consistency_aware_selection
from models.dqn_model import DuelingDQN
from models.replay_buffer import PrioritizedReplayBuffer
from models.agent import DQNAgent
import numpy as np
import torch

print("1. Bulls/cows logic...")
assert calculate_bulls_cows('1234', '1234') == (4, 0)
assert calculate_bulls_cows('1234', '4321') == (0, 4)
assert calculate_bulls_cows('1234', '1243') == (2, 2)
assert calculate_bulls_cows('1234', '5678') == (0, 0)
print("   OK")

print("2. Reward function...")
assert compute_reward(4, 0, 4, 1, True)  > 100
assert compute_reward(0, 0, 4, 1, False) < 0
assert compute_reward(2, 1, 4, 1, False) > 0
print("   OK")

print("3. Encoding...")
oh = one_hot_encode_guess('12')
assert oh.shape == (20,)
assert oh[1] == 1.0 and oh[12] == 1.0
print("   OK")

print("4. Environment per digit count...")
for nd in [2, 3, 4]:
    env = BullsAndCowsEnv(nd)
    state = env.reset()
    assert len(state) == env.state_size, f"state size mismatch for {nd}-digit"
    s2, r, done, info = env.step(0)
    assert len(s2) == env.state_size
    assert info['consistent_count'] <= env.n_actions
    assert 0 not in env.consistent_actions()   # used action removed
    print(f"   {nd}-digit: actions={env.n_actions}, state={env.state_size}, "
          f"consistent after 1 step={info['consistent_count']}")

print("5. DuelingDQN forward pass...")
for nd in [2, 3, 4]:
    env = BullsAndCowsEnv(nd)
    hidden = {2: 256, 3: 384, 4: 512}[nd]
    net = DuelingDQN(env.state_size, env.n_actions, hidden)
    x   = torch.zeros(1, env.state_size)
    out = net(x)
    assert out.shape == (1, env.n_actions), f"output shape wrong for {nd}-digit"
    print(f"   {nd}-digit: input={env.state_size}, output={env.n_actions}  OK")

print("6. PrioritizedReplayBuffer...")
buf = PrioritizedReplayBuffer(capacity=100)
for i in range(50):
    buf.push([0.0]*10, i, 1.0, [0.0]*10, 0.0)
samples, indices, weights = buf.sample(16, beta=0.4)
assert len(samples) == 16
buf.update_priorities(indices, np.random.rand(16))
print("   OK")

print("7. DQNAgent full step...")
env   = BullsAndCowsEnv(2)
agent = DQNAgent(state_size=env.state_size, n_actions=env.n_actions, hidden=256, batch_size=16)
state = env.reset()
for _ in range(20):
    action = agent.select_action(state, env.used_actions(), env.consistent_actions())
    ns, r, done, info = env.step(action)
    agent.remember(state, action, r, ns, done)
    state = ns
    if done: break
loss = agent.train_step_fn()
print(f"   loss={loss}  OK")

print("\nAll checks passed!")
