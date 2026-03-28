from itertools import permutations

# Check 1: With range(10) - includes ZERO
actions_with_zero = [''.join(map(str, p)) for p in permutations(range(10), 3)]
print(f"With range(10): {len(actions_with_zero)} actions")
print(f"  Includes 012?: {'012' in actions_with_zero}")
print(f"  Includes 987?: {'987' in actions_with_zero}")
print(f"  Includes 123?: {'123' in actions_with_zero}")

# Check 2: With range(1,10) - NO zero
actions_without_zero = [''.join(map(str, p)) for p in permutations(range(1, 10), 3)]
print(f"\nWith range(1,10): {len(actions_without_zero)} actions")
print(f"  Includes 012?: {'012' in actions_without_zero}")
print(f"  Includes 987?: {'987' in actions_without_zero}")
print(f"  Includes 123?: {'123' in actions_without_zero}")

# Check 3: Verify math
print(f"\n10P3 = 10×9×8 = {10*9*8}")
print(f"9P3 = 9×8×7 = {9*8*7}")
