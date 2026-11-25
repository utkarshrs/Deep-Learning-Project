import json
import argparse
from pathlib import Path

TASK={"classification", "regression"}
MODEL={"morgan_rdkit_mlp", "morgan_mlp","rdkit_mlp"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=str)
    p.add_argument("--task", type=str)
    args = p.parse_args()
    "Go through each task folder and parse validation_metrics.json"
    path = Path(f'./runs/search/{args.task}/{args.model}/')

    # Automatically include all date folders (for example, 2026-11-23).
    data = []
    for subdir in sorted(path.glob('*')):
        for i in range(0, 31):
            trial = subdir / f'trial_{i}' / 'validation_metrics.json'
            if trial.is_file():
                with trial.open("r") as metrics_file:
                    data.append((f"{trial.parent.name}", json.load(metrics_file)))

    if args.task == 'classification': ## Maximize macro_MCC
        print(sorted(
            ((folder, metrics["macro_MCC"]) for folder, metrics in data),
            key=lambda item: item[1],
            reverse=True,
        )[:5])
    elif args.task == 'regression': # Minimize ST-RAE
        print(sorted(
                    ((folder, metrics["macro_ST-RAE"]) for folder, metrics in data),
                    key=lambda item: item[1],
        )[:5])

   


if __name__== '__main__':
    main()