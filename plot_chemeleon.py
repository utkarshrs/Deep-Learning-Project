# Make the Task 4 figures for CheMeleon.
#
# It only reads validation files (history.jsonl, validation_metrics.json and
# summary.csv). It never opens test files. The figures are saved in plots/.
#
# Run it from the repo root:  uv run python plot_chemeleon.py

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

Path('plots').mkdir(exist_ok=True)

# The score we look at for each task, and which direction is better.
SCORE = {'classification': 'macro_MCC', 'regression': 'macro_ST-RAE'}
LABEL = {'classification': 'Validation macro MCC (higher is better)',
         'regression': 'Validation macro ST-RAE (lower is better)'}

# The config chosen on validation for each task (see docs/selection.md).
CHOSEN = {'classification': 'trial_14', 'regression': 'trial_15'}


def read_history(folder):
    # history.jsonl has one line per epoch. Turn it into a table.
    lines = Path(folder, 'history.jsonl').read_text().splitlines()
    return pd.DataFrame([json.loads(line) for line in lines])


# ---------------------------------------------------------------------------
# Figure 1: frozen encoder vs fine-tuned encoder (seed 42, default settings).
# Left column: validation score per epoch. Right column: training loss.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
for row, task in enumerate(['classification', 'regression']):
    for mode in ['frozen', 'finetuned']:
        history = read_history(f'runs/screen/chemeleon/{task}_{mode}')
        axes[row, 0].plot(history['epoch'], history[SCORE[task]], label=mode)
        axes[row, 1].plot(history['epoch'], history['train_loss'], label=mode)
    axes[row, 0].set_ylabel(LABEL[task])
    axes[row, 1].set_ylabel('Training loss (lower is better)')
    axes[row, 0].set_title(f'{task}: validation score')
    axes[row, 1].set_title(f'{task}: training loss')
for ax in axes.flat:
    ax.set_xlabel('Epoch')
    ax.legend()
fig.suptitle('CheMeleon: frozen vs fine-tuned encoder (seed 42, default settings)')
fig.tight_layout()
fig.savefig('plots/chemeleon_frozen_vs_finetuned.png', dpi=150)

# ---------------------------------------------------------------------------
# Figure 2: the chosen config trained with seeds 1 to 5.
# One line per seed shows how much the score moves from run to run.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for col, task in enumerate(['classification', 'regression']):
    for seed in range(1, 6):
        history = read_history(f'runs/seeds/{task}/chemeleon/{CHOSEN[task]}/seed_{seed}')
        axes[col].plot(history['epoch'], history[SCORE[task]], label=f'seed {seed}')
    axes[col].set_title(f'{task}: {CHOSEN[task]}')
    axes[col].set_xlabel('Epoch')
    axes[col].set_ylabel(LABEL[task])
    axes[col].legend(fontsize=8)
fig.suptitle('CheMeleon: chosen config, validation score per epoch, seeds 1 to 5')
fig.tight_layout()
fig.savefig('plots/chemeleon_chosen_config_seeds.png', dpi=150)

# ---------------------------------------------------------------------------
# Figure 3: mean +- std over seeds 1 to 5 for each config that was rerun
# (the top 5 trials from the 30-trial search, plus the default settings).
# The numbers come from summary.csv, written by rerun_top_trials.py.
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for col, task in enumerate(['classification', 'regression']):
    summary = pd.read_csv(f'runs/seeds/{task}/chemeleon/summary.csv')
    mean = summary[f'val_{SCORE[task]}_mean']
    std = summary[f'val_{SCORE[task]}_std']
    # The chosen config is orange, the others blue.
    colors = ['tab:orange' if c == CHOSEN[task] else 'tab:blue' for c in summary['config']]
    axes[col].bar(summary['config'], mean, yerr=std, capsize=4, color=colors)
    # Zoom in on the bars, otherwise the differences are too small to see.
    axes[col].set_ylim((mean - std).min() - 0.02, (mean + std).max() + 0.02)
    axes[col].set_title(task)
    axes[col].set_ylabel(LABEL[task])
    axes[col].tick_params(axis='x', rotation=45)
fig.suptitle('CheMeleon: validation mean ± std over seeds 1 to 5 (orange = chosen)')
fig.tight_layout()
fig.savefig('plots/chemeleon_seed_summary.png', dpi=150)

print('Saved 3 figures in plots/')
