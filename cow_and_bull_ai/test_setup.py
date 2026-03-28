from env.bulls_cows_env import BullsCowsEnv

print("[OK] Environment imported")
env = BullsCowsEnv(num_digits=2)
print(f"[OK] 2D Environment created: {len(env.valid_actions)} actions")
state = env.reset()
print(f"[OK] State shape: {state.shape}")
print(f"[OK] All systems initialized")
