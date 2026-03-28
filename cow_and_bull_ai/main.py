"""
main.py — entry point

Usage:
  python main.py train          # full curriculum: 2 → 3 → 4 digit
  python main.py train 2        # only 2-digit phase
  python main.py train 2 3      # 2-digit then 3-digit
  python main.py test           # evaluate all trained models
  python main.py test 4         # evaluate only 4-digit model
  python main.py trace 4        # show AI prediction trace for 4-digit
  python main.py plot           # plot training curves
"""
import sys
import os

PKG_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(PKG_DIR)
sys.path.insert(0, ROOT_DIR)


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return

    cmd = args[0].lower()

    # ── Hybrid Train (requested) ────────────────────────────────────────
    if cmd == 'hybrid_train':
        from cow_and_bull_ai.train.train_hybrid import run_hybrid_curriculum
        run_hybrid_curriculum()

    # ── Train ──────────────────────────────────────────────────────────
    elif cmd == 'train':
        from cow_and_bull_ai.train.train_dqn import run_curriculum
        phases = [int(a) for a in args[1:] if a.isdigit()] or None
        run_curriculum(phases)

    # ── Test / Evaluate ────────────────────────────────────────────────
    elif cmd == 'test':
        from cow_and_bull_ai.test.test_dqn import evaluate, print_report
        digits = [int(a) for a in args[1:] if a.isdigit()] or [2, 3, 4]
        for nd in digits:
            print(f"\n{'='*60}")
            print(f"  Evaluating {nd}-digit model  (1000 games)")
            print(f"{'='*60}")
            r = evaluate(nd, n_games=1000)
            if r:
                print_report(r)

    # ── Trace ──────────────────────────────────────────────────────────
    elif cmd == 'trace':
        from cow_and_bull_ai.test.test_dqn import trace_game
        digits = [int(a) for a in args[1:] if a.isdigit()] or [2, 3, 4]
        for nd in digits:
            print(f"\n{'='*60}")
            print(f"  Prediction trace — {nd}-digit")
            print(f"{'='*60}")
            for _ in range(3):
                trace_game(nd)

    # ── Plot ───────────────────────────────────────────────────────────
    elif cmd == 'plot':
        from cow_and_bull_ai.results.plot_results import plot_all
        plot_all()

    else:
        print(__doc__)


if __name__ == '__main__':
    main()
