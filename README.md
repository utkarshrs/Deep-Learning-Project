## Hyperparameter Finetuning
Set hyperparameters search space in conf/hparams_search directory.

```uv run python finetune.py -m hparams_search=mlp_random task <classification,regression> model <modelname> device=cpu hydra.sweeper.direction=minimize```

## Runs
For each model Optuna does hyperparameter search and run 30 trials to find the best Hyperparameter for each task for each model.

## Script to run the trials over the seed
rerun_top_trials.py is the script to run the best 5 trials (hyperparametes) over seeds 1-5 to get the average the of score.

```uv run python rerun_top_trials.py --model <model name>```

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

## CheMeleon: a pretrained molecule model
CheMeleon is a model that was already trained on a very large set of molecules (a "foundation model"). It reads a molecule as a graph (atoms are nodes, bonds are edges) and turns it into a list of numbers. We take this pretrained encoder, add our own readout head (an MLP) on top, and train it on our task.

The code is in `models/chemeleon.py` and the settings are in `conf/model/chemeleon.yaml`.

Download the pretrained weights once (Zenodo record 15460715, file `chemeleon_mp.pt`) and put them at `~/.chemprop/chemeleon_mp.pt`.

| Strategy | Overrides | What trains |
|---|---|---|
| Fine-tuning (default) | none | Readout at `readout_lr`, encoder at `encoder_lr` |
| Readout only | `model.freeze_encoder=true` | Readout only; the encoder stays frozen |

```
uv run python finetune.py model=chemeleon task=classification device=cpu
uv run python finetune.py model=chemeleon task=regression model.freeze_encoder=true device=cpu
```

For the hyperparameter search use `hparams_search=chemeleon_random` (see the Hyperparameter Finetuning section above). It searches the encoder and readout learning rates, weight decay, batch size and the readout MLP size. Run `uv run python plot_chemeleon.py` to make the plots (frozen vs fine-tuned, and the results over seeds 1-5) in the `plots` folder.

## Models Hyperparameters for the Optuna Tuning
conf/hparams_search Directory has hyperparameters for tuning

 
