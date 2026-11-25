# Classification MLP (morgan_mlp): Tuning Decisions

A short record of what we decided while tuning the Morgan-fingerprint MLP for CYP2D6/CYP3A4 classification, and why.

## 1. Method: random search with the Hydra Optuna sweeper
- **Decision:** Use `hydra-optuna-sweeper` with `RandomSampler` (`conf/hparams_search/mlp_random.yaml`) instead of writing a separate search script.
- **Why:** The repo already runs on Hydra, and `finetune.py` already trains one config. The sweeper adds the loop over configs with one config file and a small code change. Random search beats grid search because it spreads trials across orders of magnitude.
- **Code changes:**
  - `finetune.py` `main()` returns the **validation** macro score (MCC for classification). The sweeper optimises that.
  - `conf/config.yaml` gets `optional hparams_search: null`, which Hydra needs before it accepts `hparams_search=mlp_random`.
  - Optuna 2.10.1 was pulled in as a dependency of the sweeper. It worked in testing.

## 2. Search space (7 parameters, 30 trials, sampler seed 0)
| Parameter | Range | Sampling |
|---|---|---|
| `model.readout_lr` | 1e-4 to 3e-3 | log-uniform |
| `train.weight_decay` | 1e-5 to 1e-1 | log-uniform |
| `train.batch_size` | 32, 64, 128, 256 | choice |
| `readout.hidden_dim` | 128 to 2048 | choice |
| `readout.num_layers` | 2 to 6 | choice |
| `readout.dropout` | 0.0 to 0.5 | uniform |
| `readout.input_dropout` | 0.0 to 0.3 | uniform |

- **Log-uniform for LR and weight decay:** these matter on a log scale.
- **Epochs not tuned:** kept at 100. `finetune.py` already keeps the best validation epoch, which acts as early stopping.
- **Input dropout added** (`models/readouts.py`, default 0.0): randomly hides fingerprint bits during training so the model can't lean on a few substructures. This helps with sparse, high-dimensional inputs and a small dataset. The default of 0.0 leaves the baseline and `atom_jepa` unchanged.

## 3. Selection on validation only
- **Decision:** Choose every config and model by `validation_metrics.json`. Look at test only once, at the very end.
- **Why:** Choosing on test makes the test score optimistically biased.

## 4. Seeds
- **Data split seed (42):** fixed so every run uses the same train/val/test split.
- **Search trials:** all trained with seed 42.
- **Seed is not searched over.** No seed is better than another on new data. Searching over it just picks whichever seed got lucky.
- **Reruns use new seeds (1–5, later 1–10), the same list for every config.** 42 is excluded because the trials were selected on it, so reusing it would carry over that selection luck. The seed numbers themselves don't matter.

## 5. Baseline
- **Decision:** Default settings (LR 1e-3, WD 1e-2, batch 64, 3×512, dropout 0.1), run on the same seeds and with the same 100 epochs.
- **Why:** A fair comparison needs the same seeds, epochs and split for both.

## 6. Search result and confirmation
- The best search trial (trial 5) scored val MCC 0.296. The default scored 0.202 (seed 42).
- The top 4 (trials 5, 0, 29, 10) and the default were rerun on seeds 1–5:

| Config | Val MCC (seeds 1–5) |
|---|---|
| trial_0 | 0.274 ± 0.027 |
| trial_29 | 0.268 ± 0.018 |
| trial_10 | 0.267 ± 0.011 |
| trial_5 | 0.248 ± 0.008 |
| default | 0.196 ± 0.014 |

- **Trial 5 dropped** from 0.296 to 0.248. It won the search mostly through seed-42 luck, so it was rejected.
- **Trial 29 dropped:** its score was tied with the others, but it is a huge network (6×2048) that trained about 7× slower.
- **Trials 0 and 10 tied** (same 4×512 architecture). Both were run on seeds 6–10 to separate them.

## 7. Final pick: trial_10
| Config | Val MCC (10 seeds) | Worst seed |
|---|---|---|
| trial_0 | 0.267 ± 0.024 | 0.229 |
| trial_10 | 0.265 ± 0.012 | 0.247 |

- Paired difference +0.001 (p ≈ 0.7–0.85), so there's no real difference.
- **Why trial_10:** it has the same mean with half the seed-to-seed spread and a better worst case, so a single submitted run is less likely to land on a bad seed.
- **Settings:** LR 1.75e-4, WD 3.1e-3, batch 128, hidden 512, 4 layers, dropout 0.11, input dropout 0.08.

## 8. Test comparison (seeds 1–10)
| Config | Val MCC | Test MCC | Test AUROC (2D6 / 3A4) |
|---|---|---|---|
| default | 0.205 ± 0.014 | 0.108 ± 0.024 | 0.563 / 0.668 |
| trial_10 | 0.265 ± 0.012 | 0.139 ± 0.024 | 0.546 / 0.679 |

- **Test gain:** +0.031 over 10 seeds (p ≈ 0.02–0.04), about half the validation gain. It is small and not certain: on seeds 1–5 it is +0.023 (p = 0.20), with a 95% CI over test molecules of −0.018 to +0.058.
- **Test is far below validation** for both configs. Validation is optimistic because the best epoch and the settings were both chosen on it.
- **We did not switch to trial_0** even though its test score is higher (0.162). Switching on test results would be choosing a model with the test set.

## 9. Open next steps
- Optionally retry trial_10 with `train.epochs=150` on the same seeds.
- Leaderboard: the final classification pick, chosen on validation, is `morgan_rdkit_mlp` trial_0, seed 2, not `morgan_mlp`. Submit `runs/seeds/classification/morgan_rdkit_mlp/trial_0/seed_2/test_predictions.csv`. See `model_comparison_results.md`.
