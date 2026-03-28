import numpy as np
import math

def encode_state(remaining_candidates, last_guess, bulls, cows, step, num_digits):
    state = []
    
    state.extend(one_hot_encode(last_guess, num_digits))
    
    state.append(bulls / num_digits)
    state.append(cows / num_digits)
    
    total_candidates = math.perm(10, num_digits)
    candidate_ratio = len(remaining_candidates) / total_candidates
    state.append(candidate_ratio)
    
    digit_freq = digit_frequency(remaining_candidates)
    state.extend(digit_freq)
    
    state.append(step / 15.0)
    
    return np.array(state, dtype=np.float32)

def one_hot_encode(guess, num_digits):
    encoding = np.zeros((num_digits, 10), dtype=np.float32)
    for i, digit_char in enumerate(guess):
        digit = int(digit_char)
        encoding[i, digit] = 1.0
    return encoding.flatten()

def digit_frequency(candidates):
    freq = np.zeros(10, dtype=np.float32)
    if not candidates:
        return freq
    
    for candidate in candidates:
        for digit in candidate:
            freq[int(digit)] += 1
    
    freq /= (len(candidates) * len(candidates[0]) if candidates else 1)
    return freq

def get_state_size(num_digits):
    one_hot_size = num_digits * 10
    bulls_cows = 2
    candidate_ratio = 1
    digit_freq = 10
    step_norm = 1
    return one_hot_size + bulls_cows + candidate_ratio + digit_freq + step_norm
