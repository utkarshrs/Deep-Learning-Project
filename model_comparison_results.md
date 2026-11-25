# Model Comparison: Decisions, Validation and Test Results

Four models on two tasks: `morgan_mlp`, `rdkit_mlp`, `morgan_rdkit_mlp` and `morgan_rdkit_lgbm`.

- **Classification** (CYP2D6, CYP3A4): macro MCC at the 0.5 threshold, averaged over the two enzymes. Higher is better.
- **Regression** (CYP1A2, CYP2C9, CYP2D6, CYP3A4): MA-ST-RAE, i.e. ST-RAE averaged over the four enzymes. Lower is better.

Scores are mean ± std over training seeds 1–5 unless stated otherwise. The std covers seed-to-seed variation only.

## Final result

| Task | Chosen model (on validation) | Validation | Test | Test, default settings |
|---|---|---|---|---|
| Classification | `morgan_rdkit_mlp` trial_0 | 0.305 ± 0.014 | **0.204 ± 0.018** | 0.159 ± 0.009 |
| Regression | `morgan_rdkit_lgbm` trial_28 | 0.721 ± 0.003 | **0.756 ± 0.005** | 0.768 ± 0.005 |

For regression, `morgan_rdkit_mlp` trial_7 is tied with the chosen model on both validation and test. For classification, `rdkit_mlp` trial_22 is tied with the chosen model on test (0.215 ± 0.024) but lower on validation (0.276 ± 0.009), so the validation choice stands.

## 1. Decisions that apply to every model

| Decision | Why |
|---|---|
| Random search, 30 trials per model and task, with the Hydra Optuna sweeper | The repo already uses Hydra, and every model gets the same method and budget |
| Not `LightGBMTuner` | It optimises LightGBM's own loss, bypasses the sweeper, and fails with the installed versions (Optuna 2.10.1, LightGBM 4.6.0) |
| Search on training seed 42, then rerun the top trials and the default on seeds 1–5 | The best of 30 trials is partly luck. 42 is left out because the trials were selected on it |
| Training seed is not a hyperparameter | No seed is better than another on new data |
| Epochs and number of trees are not searched | The MLPs keep the epoch with the best validation score, and LightGBM stops early on validation loss |
| Choose on validation, then look at test for the locked configs | Choosing on test would make the test score optimistic |
| When configs tie, prefer the smaller or steadier one | It costs less and is less likely to land on a bad seed |

| Split | Classification | Regression | Used for |
|---|---|---|---|
| Train | 3,382 | 3,415 | Learning weights or trees |
| Validation | 715 | 728 | Choosing hyperparameters, epoch / number of trees, and final config |
| Test | 723 | 762 | Final score |

Numbers are molecules. Not every molecule is labelled for every enzyme.

**Search space, MLPs:** learning rate 1e-4 to 3e-3 (log), weight decay 1e-5 to 1e-1 (log), batch size 32 to 256, hidden size 128 to 2048, 2 to 6 layers, dropout 0 to 0.5, input dropout 0 to 0.3.

**Search space, LightGBM:** learning rate 0.01 to 0.1 (log), `num_leaves` 8 to 128 (log), `min_child_samples` 5 to 100 (log), `subsample` 0.5 to 1.0, `colsample_bytree` 0.05 to 0.5, `reg_lambda` and `reg_alpha` 1e-3 to 10 (log).

## 2. Classification

### Why these configs

- **`morgan_mlp`: trial_10.** Trial 5 won the search (0.296) but fell to 0.248 on new seeds. Trials 0 and 10 tied over 10 seeds (0.267 ± 0.024 vs 0.265 ± 0.012), and trial_10 was steadier.
- **`morgan_rdkit_mlp`: trial_0.** Trial 7 won the search (0.342) but fell to 0.293. Trial 29 has the highest mean (0.314 ± 0.019), but trial_0 (0.305 ± 0.014) is tied with it (paired p = 0.48) and is much smaller: 4×512 instead of 6×2048.
- **`rdkit_mlp`: trial_22.** Trial 27 won the search (0.313) but fell to 0.247, below the default. Trial 17 has the highest mean (0.278 ± 0.021), but trial_22 (0.276 ± 0.009) is tied with it (paired p = 0.90), steadier and smaller: 3×256 instead of 3×512.
- **`morgan_rdkit_lgbm`: trial_14.** It is the only rerun trial that beat the default (5/5 seeds).

### Results (macro MCC, higher is better)

| Model | Config | Validation | **Test** | Test CYP2D6 | Test CYP3A4 |
|---|---|---|---|---|---|
| `morgan_rdkit_mlp` | **trial_0** | 0.305 ± 0.014 | **0.204 ± 0.018** | 0.093 | 0.315 |
| | default | 0.252 ± 0.022 | 0.159 ± 0.009 | 0.060 | 0.257 |
| `rdkit_mlp` | trial_22 | 0.276 ± 0.009 | 0.215 ± 0.024 | 0.111 | 0.319 |
| | default | 0.260 ± 0.010 | 0.221 ± 0.018 | 0.133 | 0.309 |
| `morgan_rdkit_lgbm` | trial_14 | 0.167 ± 0.027 | 0.161 ± 0.019 | 0.045 | 0.278 |
| | default | 0.134 ± 0.008 | 0.133 ± 0.005 | 0.000 | 0.266 |
| `morgan_mlp` | trial_10 | 0.267 ± 0.011 | 0.133 ± 0.023 | 0.078 | 0.188 |
| | default | 0.196 ± 0.014 | 0.111 ± 0.008 | 0.050 | 0.171 |

- `morgan_rdkit_mlp` clearly beats `morgan_mlp` on test: +0.071, 95% CI +0.018 to +0.127.
- Its lead over LightGBM is not certain: +0.043, CI −0.032 to +0.126.
- `rdkit_mlp` has the highest test mean, but it is tied with `morgan_rdkit_mlp`: +0.011, CI −0.072 to +0.086. Its leads over `morgan_rdkit_lgbm` (+0.054, CI −0.015 to +0.128) and `morgan_mlp` (+0.082, CI −0.013 to +0.165) are not certain either.
- The MLPs drop by about a fifth (`rdkit_mlp`) to a half (`morgan_mlp`) from validation to test. They choose the epoch directly on validation MCC, which probably explains part of it.
- CYP2D6 is close to unpredictable for every model. LightGBM calls almost no CYP2D6 molecules positive (0% for the default, about 1% for trial_14).

## 3. Regression

### Why these configs

- **`morgan_mlp`: trial_5.** Best search score, and 0.829 ± 0.008 vs 0.842 ± 0.013 for the default over 10 seeds (better on 9/10, p = 0.04). It had the smallest spread. Trial 20 was tied with it.
- **`rdkit_mlp`: trial_5.** Best mean of the rerun trials (0.738 ± 0.006), and better than the default on 5/5 seeds (p = 0.10). Trial 10 is tied with it (0.741 ± 0.003, p = 0.33).
- **`morgan_rdkit_mlp`: trial_7.** Best mean of the rerun trials, and better than the runner-up (trial_13) on 5/5 seeds (p = 0.03).
- **`morgan_rdkit_lgbm`: trial_28.** Best mean; trial_11 is tied with it (0.722).
- **Final pick: LightGBM trial_28.** It has the best validation score, the smallest seed spread and trains fast. Its 0.006 lead over `morgan_rdkit_mlp` is within noise.

### Results (MA-ST-RAE, lower is better)

| Model | Config | Validation | **Test** | Test CYP1A2 | Test CYP2C9 | Test CYP2D6 | Test CYP3A4 |
|---|---|---|---|---|---|---|---|
| `morgan_rdkit_mlp` | trial_7 | 0.728 ± 0.009 | **0.751 ± 0.005** | 0.797 | 0.731 | 0.958 | 0.518 |
| | default | 0.759 ± 0.012 | 0.792 ± 0.017 | 0.831 | 0.783 | 0.986 | 0.566 |
| `morgan_rdkit_lgbm` | **trial_28** | 0.721 ± 0.003 | **0.756 ± 0.005** | 0.803 | 0.823 | 0.923 | 0.475 |
| | default | 0.738 ± 0.004 | 0.768 ± 0.005 | 0.818 | 0.823 | 0.950 | 0.481 |
| `rdkit_mlp` | trial_5 | 0.738 ± 0.006 | 0.769 ± 0.005 | 0.789 | 0.773 | 0.955 | 0.560 |
| | default | 0.747 ± 0.006 | 0.774 ± 0.010 | 0.790 | 0.778 | 0.955 | 0.574 |
| `morgan_mlp` | trial_5 | 0.831 ± 0.009 | 0.849 ± 0.008 | 0.893 | 0.873 | 0.977 | 0.652 |
| | default | 0.836 ± 0.011 | 0.858 ± 0.016 | 0.929 | 0.900 | 0.950 | 0.654 |

- LightGBM and `morgan_rdkit_mlp` are tied on test: 0.005 apart, 95% CI −0.024 to +0.035. Their order flips from validation, but the pick stays with the validation choice.
- Those two clearly beat `morgan_mlp`, by 0.09 to 0.10. RDKit descriptors are the biggest improvement for this task.
- `rdkit_mlp` is third. Its gaps to `morgan_rdkit_mlp` (0.018, CI −0.005 to +0.043) and LightGBM (0.014, CI −0.021 to +0.047) are within noise. It clearly beats `morgan_mlp`, by 0.079 (CI 0.038 to 0.117).
- LightGBM is better on CYP2D6 and CYP3A4, and `morgan_rdkit_mlp` on CYP2C9.

## 4. Did tuning help on test?

| Model | Classification gain (MCC) | Regression improvement (MA-ST-RAE) |
|---|---|---|
| `morgan_rdkit_mlp` | **+0.046** (5/5 seeds, p = 0.003) | **0.041** (5/5, p = 0.003) |
| `morgan_rdkit_lgbm` | +0.028 (4/5, p = 0.07) | 0.012 (5/5, p = 0.004) |
| `rdkit_mlp` | −0.006 (2/5, p = 0.74) | 0.005 (3/5, p = 0.51) |
| `morgan_mlp` | +0.023 (3/5, p = 0.20) | 0.010 (4/5, p = 0.42) |

Tuning clearly helped `morgan_rdkit_mlp` on both tasks. For the other three models, the 95% CI over test molecules includes zero.

## 5. Caveats

- **Validation scores are optimistic.** The same split chose the epoch or number of trees, the top trials and the final config.
- **Two kinds of uncertainty.** p-values are paired t-tests over 5 seeds. The 95% CIs resample test molecules (1,000 bootstrap samples). Neither is corrected for multiple comparisons.
- **Small test set.** Only 222 CYP2D6 and 536 CYP3A4 labels for classification, so small gaps mean little.
- **`morgan_mlp` classification test scores were seen earlier** (trial_10 0.139, default 0.108, trial_0 0.162, over 10 seeds). trial_10 had already been chosen on validation, and the choice was not changed. The other models' configs were chosen before we looked at their test scores.
- **`rdkit_mlp` was added last.** Its searches and reruns were done after the other models' test scores had been seen. Its configs were still chosen on validation, before its own test scores were read.

## 6. Chosen settings

| MLP config | Learning rate | Weight decay | Batch | Hidden | Layers | Dropout | Input dropout |
|---|---|---|---|---|---|---|---|
| Default (all MLPs) | 1e-3 | 1e-2 | 64 | 512 | 3 | 0.1 | 0.0 |
| `morgan_mlp` classification, trial_10 | 1.75e-4 | 3.06e-3 | 128 | 512 | 4 | 0.114 | 0.076 |
| `morgan_mlp` regression, trial_5 | 2.96e-4 | 4.67e-3 | 64 | 512 | 4 | 0.296 | 0.172 |
| `rdkit_mlp` classification, trial_22 | 3.35e-4 | 2.67e-4 | 256 | 256 | 3 | 0.034 | 0.076 |
| `rdkit_mlp` regression, trial_5 | 2.96e-4 | 4.67e-3 | 64 | 512 | 4 | 0.296 | 0.172 |
| `morgan_rdkit_mlp` classification, trial_0 | 6.47e-4 | 7.26e-3 | 256 | 512 | 4 | 0.010 | 0.250 |
| `morgan_rdkit_mlp` regression, trial_7 | 1.07e-4 | 1.61e-4 | 32 | 1024 | 5 | 0.218 | 0.268 |

| LightGBM config | Learning rate | Leaves | Min child samples | Subsample | Colsample | reg_lambda | reg_alpha |
|---|---|---|---|---|---|---|---|
| Default | 0.03 | 31 | 20 | 0.8 | 0.3 | 1.0 | 0.0 |
| Classification, trial_14 | 0.0674 | 8 | 37 | 0.635 | 0.381 | 7.06 | 0.0099 |
| Regression, trial_28 | 0.0169 | 15 | 5 | 0.717 | 0.190 | 0.610 | 0.0324 |

Runs are in `runs/seeds/<task>/<model>/<config>/seed_N/`, and the searches in `runs/search/<task>/<model>/`.
