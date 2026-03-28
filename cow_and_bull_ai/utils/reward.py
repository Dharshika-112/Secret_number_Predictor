"""
utils/reward.py
Reward shaping for Bulls & Cows DQN.

Design goals:
  1. Win early  → maximum reward (decays with steps taken)
  2. Bulls      → strong positive signal (right digit, right place)
  3. Cows       → weaker positive signal (right digit, wrong place)
  4. Zero info  → penalty (uninformative guess wastes a turn)
  5. Step cost  → small per-step penalty to encourage efficiency
"""


def compute_reward(bulls: int, cows: int, num_digits: int, step: int, won: bool, prev_bulls: int = 0, 
                   prev_candidates: int = 0, new_candidates: int = 0) -> float:
    """
    CRITICAL FIX: Reward shaping that prioritizes GAME COMPLETION + CANDIDATE REDUCTION.
    
    Key principle: Win reward DOMINATES + Candidate elimination ACCELERATES convergence.
    
    Win tiers (TRIPLED to ensure final solution is prioritized):
      step 1 → +3000  (perfect!)
      step 2 → +1500
      step 3 → +750   (target)
      step 4 → +300
      step 5+ → +60
    
    Partial credit:
      bull  → +50   (RIGHT DIGIT, RIGHT PLACE - MOST IMPORTANT)
      cow   → +5    (reduced to prevent partial info trap)
      
    Candidate Reduction (NEW - GAME CHANGER):
      reduction → +0.7 * amount  (eliminates many = good strategy)
      no reduction → -10         (uninformative guess)
      
    Progress bonus:
      bulls increase → +20 (moving toward solution)
      
    Step cost:
      -5 per step (encourage efficiency)
    """
    if won:
        # MASSIVELY INCREASED reward for completion to override partial rewards
        tier = {1: 3000.0, 2: 1500.0, 3: 750.0, 4: 300.0, 5: 60.0}
        return tier.get(step, 15.0)

    # Strong positive signal for bulls, reduced for cows
    reward = bulls * 50.0 + cows * 5.0 - 5.0  # step cost
    
    # BONUS: encourage progress toward complete solution
    if bulls > prev_bulls:
        reward += 20.0
    
    if bulls == 0 and cows == 0:
        # Strongly penalize uninformative guesses
        reward -= 20.0
    
    # NEW: CANDIDATE REDUCTION REWARD (Game changer for efficiency)
    if prev_candidates > 0 and new_candidates > 0:
        reduction = float(max(0, prev_candidates - new_candidates))
        reward += reduction * 0.7  # Reward eliminating possibilities
    elif prev_candidates > 0 and new_candidates == 0:
        # Handled by win condition, but just in case
        reward += prev_candidates * 0.7
    elif prev_candidates > 0:
        # No reduction = bad guess
        reduction = float(prev_candidates - new_candidates)
        if reduction == 0:
            reward -= 10.0
    
    return reward


def compute_reward_v2(bulls: int, cows: int, num_digits: int, step: int, won: bool) -> float:
    """
    Alternative reward: normalised by num_digits so 2/3/4-digit games
    produce comparable reward magnitudes during curriculum training.
    """
    if won:
        max_steps  = num_digits * 4
        efficiency = max(0.0, (max_steps - step) / max_steps * 50.0)
        return 100.0 + efficiency

    partial = (bulls * 6.0 + cows * 2.0) / num_digits
    penalty = -0.5 if (bulls > 0 or cows > 0) else -3.0
    return partial + penalty


def compute_reward_hybrid(
    *,
    prev_candidates: int,
    new_candidates: int,
    bulls: int,
    cows: int,
    step: int,
    done: bool,
    won: bool,
) -> float:
    """
    Reward from latest user instructions:
      +100 if exact win
      +10 * bulls
      +3  * cows
      +0.2 * candidate_reduction
      -5 if no candidate reduction
      -1 step penalty
    """
    reduction = float(max(0, prev_candidates - new_candidates))
    reward = 0.0
    if won:
        reward += 100.0
    reward += float(bulls) * 10.0
    reward += float(cows) * 3.0
    reward += reduction * 0.2
    if reduction == 0.0:
        reward -= 5.0
    reward -= 1.0
    return reward
