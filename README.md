## Hyperparameter Finetuning
Set hyperparameters search space in conf/hparams_search directory.

```uv run python finetune.py -m hparams_search=mlp_random task <classification,regression> model <modelname> device=cpu hydra.sweeper.direction=minimize```

## Runs
For each model Optuna does hyperparameter search and run 30 trials to find the best Hyperparameter for each task for each model.

## Script to run the trials over the seed
rerun_top_trials.py is the script to run the best 5 trials (hyperparametes) over seeds 1-5 to get the average the of score.

```uv pip run python rerun_top_trials.py --model <model name>```

## Atom-JEPA: how much of the encoder to train
Three strategies, all with the same readout head and 20 epochs:

| Strategy | Overrides | What trains |
|---|---|---|
| Full fine-tuning (default) | none | Readout at `readout_lr`, encoder at `encoder_lr`, from epoch 1 |
| Readout only (probe) | `model.freeze_encoder=true` | Readout only; the encoder stays frozen and in eval mode |
| LP-FT | `model.freeze_epochs=K` | Readout only for epochs 1..K, then both together |

```
uv run python finetune.py model=atom_jepa task=regression model.freeze_epochs=5
bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=model.freeze_epochs=5" < finetune.sh
```

`model.freeze_epochs` must be smaller than `train.epochs`, and cannot be combined with
`model.freeze_encoder=true`. Each line in `history.jsonl` records `encoder_frozen`, so you can see which
phase an epoch was in; checkpoint selection still keeps the best validation epoch over both phases.

### Multiple conformers
Atom-JEPA uses `model.num_conformers=5` by default. Each training step sees one random conformer per
molecule; validation and test predictions are averaged over all of them. Generate them once after
`prepare_data.sh` (splits are not changed; molecules where 5 conformers fail keep their single one):
```
uv run python make_conformers.py --num-conformers 5
bsub -env "K=5" < make_conformers.sh
```
`model.num_conformers=1` uses the original `data/conformers`.

### Faster GPU runs
`model.compile=true` compiles the encoder with `torch.compile` (CUDA only; the first minutes of the job
are spent compiling). On an A100 also use bf16; on a V100 keep fp32. The queue is set with `-q`:
```
bsub -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=model.compile=true" < finetune.sh
bsub -q gpua100 -env "MODEL=atom_jepa, TASK=regression, OVERRIDES=model.compile=true model.precision=bf16" < finetune.sh
```
If compiling fails with a C compiler error, add `module load gcc` to `finetune.sh`.

## Models Hyperparameters for the Optuna Tuning
conf/hparams_search Directory has hyperparameters for tuning

 
