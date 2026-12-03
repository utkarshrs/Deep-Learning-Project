"""Generate all figures for the 02456 CYP Inhibition report from raw run outputs."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / 'figures'
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 8.5,
    'axes.titlesize': 9.5,
    'axes.labelsize': 8.5,
    'xtick.labelsize': 7.5,
    'ytick.labelsize': 7.5,
    'legend.fontsize': 7.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.25,
    'grid.linestyle': '--',
})

C_BLUE = '#3B75AF'
C_ORANGE = '#E1812C'
C_GREEN = '#3A923A'
C_GRAY = '#8C8C8C'
C_RED = '#C03D3E'
C_PURPLE = '#9372B2'


def load_seed_scores(folder: Path, task: str, split: str = 'validation'):
    key = 'macro_ST-RAE' if task == 'regression' else 'macro_MCC'
    ep_key = 'ST-RAE' if task == 'regression' else 'MCC'
    vals = []
    per_ep = {}
    for seed in range(1, 6):
        p = folder / f'seed_{seed}' / f'{split}_metrics.json'
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        vals.append(d[key])
        for k, v in d.items():
            if isinstance(v, dict) and ep_key in v:
                per_ep.setdefault(k.split('_')[0], []).append(v[ep_key])
    arr = np.array(vals, dtype=float)
    ep_means = {k: float(np.mean(v)) for k, v in per_ep.items()}
    return float(arr.mean()), float(arr.std(ddof=1)) if len(arr) > 1 else 0.0, ep_means


def load_atomjepa(task: str):
    key = 'macro_ST-RAE' if task == 'regression' else 'macro_MCC'
    ep_key = 'ST-RAE' if task == 'regression' else 'MCC'
    strategies = ['probe', 'base', 'lpft', 'conf5', 'lpft_conf5']
    out = {}
    for s in strategies:
        dirs = sorted((ROOT / 'runs_atomjepa' / task / f'atom_jepa_{s}').glob('*'))
        d = dirs[-1]
        vm = json.loads((d / 'validation_metrics.json').read_text())
        tm = json.loads((d / 'test_metrics.json').read_text())
        hist = pd.DataFrame([json.loads(line) for line in (d / 'history.jsonl').read_text().splitlines()])
        ep_test = {k.split('_')[0]: v[ep_key] for k, v in tm.items() if isinstance(v, dict) and ep_key in v}
        out[s] = {
            'val': vm[key],
            'test': tm[key],
            'ep_test': ep_test,
            'history': hist,
        }
    return out


# -------------------------------------------------------------------------
# Figure 1: Baselines validation comparison (Default vs Tuned, 5 seeds)
# -------------------------------------------------------------------------
def make_fig1():
    models = [
        ('morgan_mlp', 'Morgan\nMLP', 'trial_5', 'trial_10'),
        ('rdkit_mlp', 'RDKit\nMLP', 'trial_5', 'trial_22'),
        ('morgan_rdkit_mlp', 'M+R\nMLP', 'trial_7', 'trial_0'),
        ('morgan_rdkit_lgbm', 'M+R\nLGBM', 'trial_28', 'trial_14'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55))

    for ax, task, ylabel, title, chosen_model in [
        (axes[0], 'regression', 'Val MA-ST-RAE (lower is better)', 'Regression (Direct Inhibition)', 'morgan_rdkit_lgbm'),
        (axes[1], 'classification', 'Val Macro MCC (higher is better)', 'Classification (TDI)', 'morgan_rdkit_mlp'),
    ]:
        x = np.arange(len(models))
        w = 0.36
        def_m, def_s, tun_m, tun_s = [], [], [], []
        for m_name, _, reg_t, cls_t in models:
            t_cfg = reg_t if task == 'regression' else cls_t
            dm, ds, _ = load_seed_scores(ROOT / 'runs/seeds' / task / m_name / 'default', task, 'validation')
            tm, ts, _ = load_seed_scores(ROOT / 'runs/seeds' / task / m_name / t_cfg, task, 'validation')
            def_m.append(dm); def_s.append(ds)
            tun_m.append(tm); tun_s.append(ts)

        ax.bar(x - w/2, def_m, w, yerr=def_s, capsize=2.5, color=C_GRAY, alpha=0.8, label='Default')
        colors = [C_ORANGE if m[0] == chosen_model else C_BLUE for m in models]
        bars = ax.bar(x + w/2, tun_m, w, yerr=tun_s, capsize=2.5, color=colors, label='Tuned (orange = chosen)')
        # Add clean legend proxy for chosen
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in models])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        if task == 'regression':
            ax.set_ylim(0.68, 0.87)
        else:
            ax.set_ylim(0.10, 0.35)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_GRAY, alpha=0.8, label='Default'),
        plt.Rectangle((0, 0), 1, 1, color=C_BLUE, label='Tuned'),
        plt.Rectangle((0, 0), 1, 1, color=C_ORANGE, label='Selected baseline'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / 'fig1_baselines_val.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


# -------------------------------------------------------------------------
# Figure 2: Atom-JEPA strategies (validation)
# -------------------------------------------------------------------------
def make_fig2(aj_reg, aj_cls):
    order = ['probe', 'base', 'lpft', 'conf5', 'lpft_conf5']
    labels = ['Probe\n(frozen)', 'Base\n(1 conf)', 'LP-FT\n(1 conf)', '5-Conf\n(full FT)', 'LP-FT +\n5-Conf']
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.45))

    for ax, data, chosen, ylabel, title, ylim in [
        (axes[0], aj_reg, 'conf5', 'Val MA-ST-RAE (lower is better)', 'Regression (Direct Inhibition)', (0.60, 0.80)),
        (axes[1], aj_cls, 'lpft', 'Val Macro MCC (higher is better)', 'Classification (TDI)', (0.12, 0.41)),
    ]:
        vals = [data[k]['val'] for k in order]
        colors = [C_ORANGE if k == chosen else C_BLUE for k in order]
        bars = ax.bar(np.arange(len(order)), vals, width=0.62, color=colors)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + (ylim[1]-ylim[0])*0.025, f'{v:.3f}',
                    ha='center', va='bottom', fontsize=7)
        ax.set_xticks(np.arange(len(order)))
        ax.set_xticklabels(labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(*ylim)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_BLUE, label='Evaluated strategy'),
        plt.Rectangle((0, 0), 1, 1, color=C_ORANGE, label='Selected on validation'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / 'fig2_atomjepa_val.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


# -------------------------------------------------------------------------
# Figure 3: CheMeleon top-5 + default validation summary (5 seeds)
# -------------------------------------------------------------------------
def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.45))
    for ax, task, chosen, ylabel, title in [
        (axes[0], 'regression', 'trial_15', 'Val MA-ST-RAE (lower is better)', 'Regression (Direct Inhibition)'),
        (axes[1], 'classification', 'trial_14', 'Val Macro MCC (higher is better)', 'Classification (TDI)'),
    ]:
        df = pd.read_csv(ROOT / 'runs/seeds' / task / 'chemeleon' / 'summary.csv')
        col_m = f'val_{"macro_ST-RAE" if task == "regression" else "macro_MCC"}_mean'
        # Recompute sample std (ddof=1) from raw seed files if available, else fallback to summary
        means, stds = [], []
        for cfg in df['config']:
            m, s, _ = load_seed_scores(ROOT / 'runs/seeds' / task / 'chemeleon' / cfg, task, 'validation')
            if np.isnan(m):
                row = df[df['config'] == cfg].iloc[0]
                m = float(row[col_m])
                s = float(row[col_m.replace('_mean', '_std')])
            means.append(m); stds.append(s)
        colors = [C_ORANGE if c == chosen else (C_GRAY if c == 'default' else C_BLUE) for c in df['config']]
        x = np.arange(len(df))
        ax.bar(x, means, yerr=stds, capsize=2.5, width=0.62, color=colors)
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace('_', ' ') for c in df['config']], rotation=25, ha='right')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        lo = min(m - s for m, s in zip(means, stds))
        hi = max(m + s for m, s in zip(means, stds))
        pad = (hi - lo) * 0.25
        ax.set_ylim(lo - pad, hi + pad)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=C_ORANGE, label='Selected on validation'),
        plt.Rectangle((0, 0), 1, 1, color=C_BLUE, label='Other top-5 trials'),
        plt.Rectangle((0, 0), 1, 1, color=C_GRAY, label='Default'),
    ]
    fig.legend(handles=handles, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / 'fig3_chemeleon_val.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


# -------------------------------------------------------------------------
# Appendix Fig A1: Atom-JEPA validation curves over epochs
# -------------------------------------------------------------------------
def make_figA1(aj_reg, aj_cls):
    order = [
        ('probe', 'Probe (frozen)', C_GRAY, '--'),
        ('base', 'Base (1 conf)', C_BLUE, '-'),
        ('lpft', 'LP-FT (1 conf)', C_ORANGE, '-'),
        ('conf5', '5-Conf (full FT)', C_GREEN, '-'),
        ('lpft_conf5', 'LP-FT + 5-Conf', C_PURPLE, '-.'),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6))
    for ax, data, key, ylabel, title in [
        (axes[0], aj_reg, 'macro_ST-RAE', 'Val MA-ST-RAE (lower is better)', 'Atom-JEPA: Regression'),
        (axes[1], aj_cls, 'macro_MCC', 'Val Macro MCC (higher is better)', 'Atom-JEPA: Classification'),
    ]:
        for k, label, col, ls in order:
            h = data[k]['history']
            ax.plot(h['epoch'], h[key], label=label, color=col, linestyle=ls, linewidth=1.4)
        ax.axvline(5, color='black', linestyle=':', linewidth=1.0, alpha=0.6)
        ax.text(5.2, ax.get_ylim()[0] + 0.05*(ax.get_ylim()[1]-ax.get_ylim()[0]),
                'LP-FT\nunfreeze', fontsize=6.5, alpha=0.75)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xticks([1, 5, 10, 15, 20])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / 'figA1_atomjepa_curves.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


# -------------------------------------------------------------------------
# Appendix Fig A2: CheMeleon frozen vs fine-tuned screening
# -------------------------------------------------------------------------
def make_figA2():
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.2))
    for row, (task, key, ylabel) in enumerate([
        ('regression', 'macro_ST-RAE', 'Val MA-ST-RAE (lower)'),
        ('classification', 'macro_MCC', 'Val Macro MCC (higher)'),
    ]):
        for mode, col, label in [('frozen', C_BLUE, 'Frozen encoder'), ('finetuned', C_ORANGE, 'Fine-tuned encoder')]:
            p = ROOT / 'runs/screen/chemeleon' / f'{task}_{mode}' / 'history.jsonl'
            h = pd.DataFrame([json.loads(line) for line in p.read_text().splitlines()])
            axes[row, 0].plot(h['epoch'], h[key], color=col, label=label, linewidth=1.4)
            axes[row, 1].plot(h['epoch'], h['train_loss'], color=col, label=label, linewidth=1.4)
        axes[row, 0].set_ylabel(ylabel)
        axes[row, 1].set_ylabel('Training loss')
        axes[row, 0].set_title(f'{task.capitalize()}: validation score')
        axes[row, 1].set_title(f'{task.capitalize()}: training loss')
    for ax in axes[1]:
        ax.set_xlabel('Epoch')
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    fig.savefig(OUT / 'figA2_chemeleon_screen.png', dpi=300, bbox_inches='tight')
    plt.close(fig)


# -------------------------------------------------------------------------
# Appendix Fig A3: Per-enzyme test performance for the 3 final models
# -------------------------------------------------------------------------
def make_figA3(aj_reg, aj_cls):
    _, _, base_reg_ep = load_seed_scores(ROOT / 'runs/seeds/regression/morgan_rdkit_lgbm/trial_28', 'regression', 'test')
    _, _, base_cls_ep = load_seed_scores(ROOT / 'runs/seeds/classification/morgan_rdkit_mlp/trial_0', 'classification', 'test')
    _, _, chem_reg_ep = load_seed_scores(ROOT / 'runs/seeds/regression/chemeleon/trial_15', 'regression', 'test')
    _, _, chem_cls_ep = load_seed_scores(ROOT / 'runs/seeds/classification/chemeleon/trial_14', 'classification', 'test')

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.55), gridspec_kw={'width_ratios': [1.6, 1.0]})

    # Regression
    eps_r = ['CYP1A2', 'CYP2C9', 'CYP2D6', 'CYP3A4']
    x = np.arange(len(eps_r))
    w = 0.25
    axes[0].bar(x - w, [base_reg_ep[e] for e in eps_r], w, color=C_GRAY, label='Baseline (LGBM / MLP)')
    axes[0].bar(x,     [aj_reg['conf5']['ep_test'][e] for e in eps_r], w, color=C_ORANGE, label='Atom-JEPA')
    axes[0].bar(x + w, [chem_reg_ep[e] for e in eps_r], w, color=C_BLUE, label='CheMeleon')
    axes[0].set_xticks(x); axes[0].set_xticklabels(eps_r)
    axes[0].set_ylabel('Test ST-RAE (lower is better)')
    axes[0].set_title('Regression: per-enzyme test ST-RAE')
    axes[0].set_ylim(0.35, 1.06)

    # Classification
    eps_c = ['CYP2D6', 'CYP3A4']
    x2 = np.arange(len(eps_c))
    axes[1].bar(x2 - w, [base_cls_ep[e] for e in eps_c], w, color=C_GRAY)
    axes[1].bar(x2,     [aj_cls['lpft']['ep_test'][e] for e in eps_c], w, color=C_ORANGE)
    axes[1].bar(x2 + w, [chem_cls_ep[e] for e in eps_c], w, color=C_BLUE)
    axes[1].set_xticks(x2); axes[1].set_xticklabels(eps_c)
    axes[1].set_ylabel('Test MCC (higher is better)')
    axes[1].set_title('Classification: per-enzyme test MCC')
    axes[1].set_ylim(0.0, 0.45)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=[0, 0.08, 1, 1])
    fig.savefig(OUT / 'figA3_per_enzyme_test.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

    print('=== EXACT PER-ENZYME TEST MEANS ===')
    print('Reg Baseline (LGBM trial_28):', base_reg_ep)
    print('Reg Atom-JEPA (conf5):       ', aj_reg['conf5']['ep_test'])
    print('Reg CheMeleon (trial_15):    ', chem_reg_ep)
    print('Cls Baseline (M+R MLP t_0):  ', base_cls_ep)
    print('Cls Atom-JEPA (lpft):        ', aj_cls['lpft']['ep_test'])
    print('Cls CheMeleon (trial_14):    ', chem_cls_ep)


if __name__ == '__main__':
    aj_reg = load_atomjepa('regression')
    aj_cls = load_atomjepa('classification')
    make_fig1()
    make_fig2(aj_reg, aj_cls)
    make_fig3()
    make_figA1(aj_reg, aj_cls)
    make_figA2()
    make_figA3(aj_reg, aj_cls)
    print('All 6 figures saved to', OUT)
