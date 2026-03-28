"""
results/plot_results.py
Plots training curves and evaluation metrics from saved history JSON files.
Requires: matplotlib
"""
import os
import json
import sys

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT_DIR)

try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False
    print("[!] matplotlib not installed. Run: pip install matplotlib")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def smooth(values: list, window: int = 200) -> list:
    out = []
    for i in range(len(values)):
        start = max(0, i - window)
        out.append(sum(values[start:i+1]) / (i - start + 1))
    return out


def plot_phase(ax_win, ax_loss, ax_steps, history: list, label: str, color: str):
    episodes = [h['ep']      for h in history]
    wins     = [h['won']     for h in history]
    losses   = [h['loss']    for h in history]
    steps    = [h['steps']   for h in history]

    win_smooth   = smooth(wins,   200)
    loss_smooth  = smooth(losses, 200)
    steps_smooth = smooth(steps,  200)

    ax_win.plot(episodes,  win_smooth,   color=color, label=label, linewidth=1.5)
    ax_loss.plot(episodes, loss_smooth,  color=color, label=label, linewidth=1.5)
    ax_steps.plot(episodes, steps_smooth, color=color, label=label, linewidth=1.5)


def plot_all():
    if not HAS_MPL:
        return

    fig = plt.figure(figsize=(16, 10))
    fig.suptitle('Bulls & Cows DQN — Curriculum Training', fontsize=14, fontweight='bold')
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

    ax_win   = fig.add_subplot(gs[0, :])   # Win rate — full width top
    ax_loss  = fig.add_subplot(gs[1, 0])
    ax_steps = fig.add_subplot(gs[1, 1])
    ax_dist  = fig.add_subplot(gs[1, 2])

    colors = {2: '#2196F3', 3: '#4CAF50', 4: '#FF5722'}

    for nd in [2, 3, 4]:
        path = os.path.join(DATA_DIR, f'history_{nd}digit.json')
        if not os.path.exists(path):
            print(f"  [!] No history for {nd}-digit at {path}")
            continue
        with open(path) as f:
            history = json.load(f)
        plot_phase(ax_win, ax_loss, ax_steps, history, f'{nd}-digit', colors[nd])

    ax_win.set_title('Win Rate (smoothed, window=200)')
    ax_win.set_xlabel('Episode')
    ax_win.set_ylabel('Win Rate')
    ax_win.set_ylim(0, 1.05)
    ax_win.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
    ax_win.legend()
    ax_win.grid(True, alpha=0.3)

    ax_loss.set_title('Training Loss (smoothed)')
    ax_loss.set_xlabel('Episode')
    ax_loss.set_ylabel('Huber Loss')
    ax_loss.legend()
    ax_loss.grid(True, alpha=0.3)

    ax_steps.set_title('Avg Steps per Episode (smoothed)')
    ax_steps.set_xlabel('Episode')
    ax_steps.set_ylabel('Steps')
    ax_steps.legend()
    ax_steps.grid(True, alpha=0.3)

    # Steps distribution bar chart from curriculum summary
    summary_path = os.path.join(DATA_DIR, 'curriculum_summary.json')
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summaries = json.load(f)
        labels = [f"{s['num_digits']}-digit" for s in summaries]
        win_rates = [s['final_win_rate'] for s in summaries]
        bars = ax_dist.bar(labels, win_rates, color=[colors[s['num_digits']] for s in summaries])
        for bar, wr in zip(bars, win_rates):
            ax_dist.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                         f'{wr:.1%}', ha='center', va='bottom', fontsize=10)
        ax_dist.set_title('Final Win Rate by Phase')
        ax_dist.set_ylabel('Win Rate')
        ax_dist.set_ylim(0, 1.1)
        ax_dist.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0%}'))
        ax_dist.grid(True, alpha=0.3, axis='y')

    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'training_curves.png')
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"\n  Plot saved: {out_path}")
    plt.show()


if __name__ == '__main__':
    plot_all()
