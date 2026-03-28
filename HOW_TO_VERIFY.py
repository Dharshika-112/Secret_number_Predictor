"""
HOW TO CHECK IF AI PREDICTS CORRECTLY
======================================

There are 4 main ways to verify if your Bulls & Cows AI is making correct predictions:

"""

print("""
╔════════════════════════════════════════════════════════════════════════╗
║  HOW TO VERIFY IF AI PREDICTS CORRECTLY                               ║
╚════════════════════════════════════════════════════════════════════════╝


METHOD 1: QUICK TEST (3 Example Games)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Shows step-by-step predictions with feedback:

  python verify_predictions.py 1

Output shows:
  ✓ Secret number
  ✓ Each guess made by AI
  ✓ Feedback (bulls & cows)
  ✓ Whether AI won or lost
  ✓ How many steps needed

Example:
  Secret: 56
  Step 1: Guess '68' → Bulls: 0, Cows: 1
  Step 2: Guess '36' → Bulls: 1, Cows: 0
  ...
  Result: [LOSS] Failed in 6 steps


METHOD 2: 100-GAME TEST (Fast Accuracy Check)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Test on 100 random games (~2 minutes):

  python verify_predictions.py 2

Shows:
  • Total wins (percentage of games won)
  • Accuracy in ≤3 guesses (main metric)
  • Distribution graph showing steps needed
  • Overall assessment

Output example:
  Total Wins: 70 (70.00%)
  Wins in ≤3 guesses: 21 (21.00%)
  
  Step Distribution:
  Step 1:    1 ( 1.00%)
  Step 2:    9 ( 9.00%) █
  Step 3:   11 (11.00%) ██
  Step 4:   12 (12.00%) ██
  Step 5:   19 (19.00%) ███
  Step 6:   18 (18.00%) ███
  LOSS:     30 (30.00%) ██████


METHOD 3: 500-GAME TEST (Comprehensive Check)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

More statistically significant test (~10 minutes):

  python verify_predictions.py 3

Better confidence in accuracy estimates with larger sample size.


METHOD 4: FULL EVALUATION (2000-Game Test)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Definitive accuracy test with 95% confidence interval (~40 minutes):

  python verify_predictions.py 4

Shows:
  • Exact accuracy with statistical confidence
  • Very reliable results
  • Detailed performance breakdown


INTERPRETATION GUIDE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

What do the results mean?

✓ CORRECT: AI made the right guess → found the secret
  [CORRECT] Won in ≤3 guesses! ✓        → GOOD (target achieved)
  [CORRECT] Won but took 5 guesses      → OK (but slow)

✗ LOSS: AI didn't find the secret before max steps
  [LOSS] Failed to guess in 7 steps      → BAD (model needs training)


ACCURACY TARGETS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

For 2-digit:  Aim for >90% wins in ≤3 guesses
For 3-digit:  Aim for >90% wins in ≤3 guesses

Examples:

Bad (< 50%):    "Wins in ≤3 guesses: 5 (25.0%)" → Model is undertrained
Fair (50-80%):  "Wins in ≤3 guesses: 15 (60.0%)" → Better, but train more
Good (80-90%):  "Wins in ≤3 guesses: 20 (85.0%)" → Close to target
Great (>90%):   "Wins in ≤3 guesses: 22 (92.0%)" → Target achieved!


WHAT EACH METRIC MEANS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

"Total Wins": AI found the secret before running out of steps
  70 (70.00%) means AI won 70 out of 100 games

"Wins in ≤3 guesses": AI found it efficiently (in 1, 2, or 3 steps)
  21 (21.00%) means only 21 of 100 games were won quickly
  This is the MAIN METRIC we care about

"Step Distribution":
  Step 1: Perfect guesses (very rare)
  Step 2: Excellent (good strategy)
  Step 3: Target zone (efficient enough)
  Step 4+: Too slow (model could be smarter)
  LOSS: Total failures (model failed entirely)


REAL EXAMPLE ANALYSIS
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Test Result:
  Total Wins: 70 (70.00%)
  Wins in ≤3 guesses: 21 (21.00%)
  
  Step 1:    1
  Step 2:    9
  Step 3:   11  ← These count toward "≤3 guesses"
  Step 4+:  49  ← Wins but too slow
  LOSS:     30  ← Failures

Interpretation:
  ✓ AI is learning (70% win rate is decent)
  ✗ Not efficient enough (only 21% in ≤3 guesses)
  → Model needs more training or better reward design


WORKFLOW FOR VERIFICATION
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Quick sanity check
   python verify_predictions.py 1
   → Check if model is loaded and working at all

2. Check accuracy during training
   python verify_predictions.py 2
   → Monitor progress every 5000-10000 episodes

3. Final verification
   python verify_predictions.py 4
   → Get definitive results on 2000 games


TROUBLESHOOTING
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Problem: "No trained models found"
Solution: Run training first
  python train_reward_optimized.py

Problem: "Low accuracy (below 50%)"
Solution: Model is undertrained
  → Check reward design is correct
  → Train for more episodes (30k-50k)
  → Verify curriculum learning (2D→3D transfer)

Problem: "Accuracy stuck at 60-70%"
Solution: Model has plateaued
  → Increase batch size or learning rate
  → Improve reward signal
  → Train longer with different hyperparameters

Problem: Specific game always fails
  Example: Secret "54" keeps failing
  → Check if reward is properly penalizing information-less guesses
  → Maybe model hasn't seen this pattern enough


SUMMARY
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Quick Check:        python verify_predictions.py 1 (3 games, shows details)
Accuracy Check:     python verify_predictions.py 2 (100 games, ~2 min)
Comprehensive:      python verify_predictions.py 3 (500 games, ~10 min)
Definitive Test:    python verify_predictions.py 4 (2000 games, ~40 min)

Target: ≥90% accuracy in ≤3 guesses

╚════════════════════════════════════════════════════════════════════════╝
""")
