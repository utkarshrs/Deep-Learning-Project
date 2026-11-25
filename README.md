## Hyperparameter Finetuning
Set hyperparameters search space in conf/hparams_search directory.

```uv run python finetune.py -m hparams_search=mlp_random task <classification,regression> model <modelname> device=cpu hydra.sweeper.direction=minimize```

## Runs
For each model Optuna does hyperparameter search and run 30 trials to find the best Hyperparameter for each task for each model.

## Script to run the trials over the seed
rerun_top_trials.py is the script to run the best 5 trials (hyperparametes) over seeds 1-5 to get the average the of score.

```uv pip run python rerun_top_trials.py --model <model name>```

## Models Hyperparameters for the Optuna Tuning
conf/hparams_search Directory has hyperparameters for tuning

 
