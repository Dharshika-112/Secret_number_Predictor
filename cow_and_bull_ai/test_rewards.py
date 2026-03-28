import sys
sys.path.insert(0, '..')
from env.bulls_cows_env import BullsCowsEnv

env = BullsCowsEnv(num_digits=2)

# Test reward on 2-digit game
for _ in range(5):
    state = env.reset()
    total_reward = 0
    steps = 0
    done = False
    
    while not done and steps < 20:
        import numpy as np
        valid_actions = np.array([i for i in range(len(env.valid_actions)) if i not in env.get_used_actions()])
        action = np.random.choice(valid_actions)
        next_state, reward, done, won = env.step(action)
        total_reward += reward
        steps += 1
        print(f"  Step {steps}: Guess={env.action_to_guess[action]}, Reward={reward:+.1f}, Done={done}, Won={won}")
    
    print(f"Episode total reward: {total_reward:.1f}, Steps: {steps}, Won: {env.guesses_feedback[-1][1] == 2}")
    print()
