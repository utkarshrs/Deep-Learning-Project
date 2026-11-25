#!/usr/bin/env python3
"""Rerun the best random-search trials on several training seeds and compare them.

For each task it:
  1. finds the latest search in runs/search/<task>/<model>/ (or the one given with --search-dir),
  2. ranks the trials by VALIDATION macro score (MCC: higher is better, ST-RAE: lower is better),
  3. reruns the top N trials, plus the default settings, on the given seeds with finetune.py,
  4. prints mean ± std validation score per config, plus the paired difference to the default,
     and saves that table to runs/seeds/<task>/<model>/summary.csv.

Runs that already have validation_metrics.json are skipped, so you can stop and resume it.
Test metrics are never read, so they can't influence the choice.

  uv run python rerun_top_trials.py                          # both tasks, top 5, seeds 1-5
  uv run python rerun_top_trials.py --tasks regression --top 3 --seeds 1 2 3 4 5 6 7 8 9 10
  uv run python rerun_top_trials.py --dry-run                # show what would run
  uv run python rerun_top_trials.py --summary-only           # only print the comparison
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

METRIC = {'classification': ('macro_MCC', True),        # (key, higher_is_better)
          'regression': ('macro_ST-RAE', False)}
TUNED_PREFIXES = ('model.', 'train.', 'readout.')        # overrides copied from a trial


def latest_search(task, model):
    searches = sorted(p for p in (Path('runs/search') / task / model).glob('*') if p.is_dir())
    if not searches:
        sys.exit(f'No search found in runs/search/{task}/{model}/. Run the random search first.')
    return searches[-1]


def rank_trials(search_dir, task):
    key, higher = METRIC[task]
    trials = []
    for d in search_dir.glob('trial_*'):
        f = d / 'validation_metrics.json'
        if not f.exists():
            continue                                     # failed or unfinished trial
        score = json.loads(f.read_text())[key]
        if score is None:
            continue
        overrides = yaml.safe_load((d / '.hydra' / 'overrides.yaml').read_text())
        tuned = [o for o in overrides if o.startswith(TUNED_PREFIXES)]
        trials.append({'name': d.name, 'score': score, 'overrides': tuned})
    return sorted(trials, key=lambda t: t['score'], reverse=higher)


def run_config(name, overrides, task, args):
    out = Path('runs/seeds') / task / args.model / name
    missing = [s for s in args.seeds if not (out / f'seed_{s}' / 'validation_metrics.json').exists()]
    if not missing:
        print(f'  {name}: all seeds already done, skipping')
        return
    cmd = [sys.executable, 'finetune.py', '-m', f'model={args.model}', f'task={task}',
           f'device={args.device}', *overrides, *args.extra,
           'seed=' + ','.join(map(str, missing)),
           f'hydra.sweep.dir={out}', 'hydra.sweep.subdir=seed_${seed}']
    print(f'  {name}: seeds {missing}\n    ' + ' '.join(cmd[2:]), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, check=True)                  # list args: no shell word-splitting issues


def load_scores(task, name, args):
    key, _ = METRIC[task]
    out = Path('runs/seeds') / task / args.model / name
    scores = {}
    for s in args.seeds:
        f = out / f'seed_{s}' / 'validation_metrics.json'
        if f.exists():
            scores[s] = json.loads(f.read_text())[key]
    return scores


def summarize(task, configs, args):
    key, higher = METRIC[task]
    base = load_scores(task, 'default', args) if args.default else {}
    rows = []
    for name, search_score in configs:
        s = load_scores(task, name, args)
        if not s:
            continue
        v = np.array(list(s.values()))
        row = {'name': name, 'mean': v.mean(), 'std': v.std(), 'n': len(v), 'search': search_score}
        shared = [k for k in s if k in base]
        if name != 'default' and shared:
            diff = np.array([s[k] - base[k] for k in shared])
            better = (diff > 0) if higher else (diff < 0)
            row['vs'] = f'{diff.mean():+.4f} (better on {better.sum()}/{len(shared)})'
        rows.append(row)
    rows.sort(key=lambda r: r['mean'], reverse=higher)
    arrow = 'higher' if higher else 'lower'
    print(f'\n=== {task}: validation {key} over seeds {args.seeds} ({arrow} is better) ===')
    print(f'{"config":10s} {"mean ± std":>17s} {"n":>3s} {"search (seed 42)":>17s}  vs default')
    for r in rows:
        search = '' if r['search'] is None else f'{r["search"]:.4f}'
        print(f'{r["name"]:10s} {r["mean"]:.4f} ± {r["std"]:.4f} {r["n"]:3d} {search:>17s}  {r.get("vs", "")}')

    out = Path('runs/seeds') / task / args.model / 'summary.csv'
    pd.DataFrame([{'config': r['name'], f'val_{key}_mean': r['mean'], f'val_{key}_std': r['std'],
                   'n_seeds': r['n'], 'seeds': ' '.join(map(str, args.seeds)),
                   f'search_{key}_seed42': r['search'], 'vs_default': r.get('vs', '')} for r in rows]
                 ).to_csv(out, index=False)
    print(f'Saved to {out}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', default='morgan_mlp')
    p.add_argument('--tasks', nargs='+', default=['classification', 'regression'], choices=list(METRIC))
    p.add_argument('--top', type=int, default=5, help='number of best trials to rerun')
    p.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3, 4, 5],
                   help='training seeds; avoid 42, which the search selected on')
    p.add_argument('--search-dir', type=Path, help='specific search folder (only with a single task)')
    p.add_argument('--device', default='cpu')
    p.add_argument('--no-default', dest='default', action='store_false',
                   help='do not run the default settings as a baseline')
    p.add_argument('--dry-run', action='store_true', help='print the commands without running them')
    p.add_argument('--summary-only', action='store_true', help='only print the comparison')
    p.add_argument('extra', nargs='*', help='extra Hydra overrides for every run, e.g. train.epochs=150')
    args = p.parse_args()
    if args.search_dir and len(args.tasks) != 1:
        p.error('--search-dir needs exactly one task in --tasks')
    if 42 in args.seeds:
        print('Warning: seed 42 is the seed the search selected on; its scores are optimistic.')

    for task in args.tasks:
        search_dir = args.search_dir or latest_search(task, args.model)
        top = rank_trials(search_dir, task)[:args.top]
        print(f'\n### {task}: top {len(top)} trials from {search_dir}')
        for t in top:
            print(f'  {t["name"]:9s} {METRIC[task][0]} {t["score"]:.4f}  {" ".join(t["overrides"])}')

        configs = [(t['name'], t['score']) for t in top] + ([('default', None)] if args.default else [])
        if not args.summary_only:
            for t in top:
                run_config(t['name'], t['overrides'], task, args)
            if args.default:
                run_config('default', [], task, args)
        if not args.dry_run:
            summarize(task, configs, args)


if __name__ == '__main__':
    main()
