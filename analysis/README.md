# Reproduce the FD001 experiments

This standalone analysis tests a warning for **30 or fewer remaining simulated operating cycles**. Its only inputs are the authentic FD001 NASA text files in `../data/`. No company data, engine IDs, current cycle numbers, operating settings, endpoint labels, or future readings are used as predictors. The model has no real-world maintenance or safety qualification.

## Run

Use Python 3.12 in an isolated environment. From this folder:

```text
python -m pip install -r requirements.txt
python run_experiment.py select
python run_experiment.py test
python summarize_errors.py
```

The first step of the analysis (`select`) opens **only** `train_FD001.txt`. It checks the SHA-256 hash, builds the engine folds, compares a fixed hyperparameter grid, and saves all four selections plus the preferred approach in `results/selection_lock.json`. The `test` command requires that lock and the same source-code hash. It refits all four selected configurations on all training engines and evaluates one last observed window for each official test engine. The third script records descriptive error tables without changing any predictions. The scripts work from any current directory. Pass `--data-dir PATH` to override the input directory, `--out-dir PATH` to write a fresh results directory, or `--jobs 1` to train forests on one thread. Use the same override for every stage where applicable. The code verifies exact input bytes; avoid newline conversion in the NASA text files.

## Design

- **Outcomes.** For training, RUL is the engine's final cycle minus its current cycle. A label is positive when RUL ≤30, including the terminal cycle (RUL=0) and the boundary (RUL=30). Test outcomes are the 100 official endpoint RUL labels aligned to ascending engine ID. Test engine IDs are independent of the same numeric IDs in training.
- **Inputs.** Twenty-one current sensor values, or the same 21 values plus 21 within-engine means and 21 least-squares slopes. Each window contains the current observation and its nine immediate predecessors. Slopes are in sensor units per simulated cycle. Cycles 1–9 are omitted in **both** comparisons. Input assertions check cycle continuity, ordering, nonfinite values, and two example means/slopes against independent arithmetic.
- **Validation.** Five-fold `GroupKFold` on training engines, deterministic without shuffle. Folds balance eligible cycles without ever splitting an engine. Exact constant features are removed within each fit. Logistic regression additionally standardizes nonconstant columns on its fitting fold. No resampling, class weighting, probability calibration, endpoint clipping, or threshold optimization is used. Forests do not receive standardized features.
- **Settings.** L2 logistic regression, `C` ∈ {0.1, 1, 10}, `lbfgs`, 3,000 maximum iterations, tolerance 1e−7. Random forest: 160 bootstrap trees, square-root feature sampling, unrestricted depth, minimum samples per leaf ∈ {2, 5, 10}. Gini criterion and normal class weighting. Forest seed 6630. Each candidate is fit separately in every fold; the warning probability threshold is always 0.5.
- **Selection.** Choose the highest unweighted arithmetic mean of the five fold-level F1 scores for each comparison. Choose the preferred comparison by this same score, before test evaluation. An exact tie keeps the first declared setting or comparison. Also output pooled out-of-fold F1, which is a separate statistic and does not select the settings.
- **Evaluation.** Each official test engine contributes exactly one record (its final observed window). For each fixed approach report TP, FP, TN, FN, precision, recall, F1, false-positive rate, balanced accuracy, and accuracy. Positive means a near-end warning; e.g., a false negative is an engine actually within 30 cycles that was not flagged. Cycle-level validation and endpoint-level test scores measure different populations.
- **Exploratory uncertainty.** For each family, compare history versus current inputs on the same 100 test engines. Recompute the F1 difference on 10,000 paired engine resamples with replacement (seed 6630, percentile 95% interval); these intervals are descriptive, conditional on the fitted models, and do not incorporate retraining variability. Small apparent gains or losses on 25 true warning cases have limited precision.

## Result files

| File under `results/` | Contents |
|---|---|
| `engine_folds.json` | Exact fitting/validation engine IDs for every fold. |
| `cv_folds.csv`, `cv_candidates.csv` | All candidate and fold metrics; means and F1 dispersion. |
| `selection_lock.json` | Four settings, preferred approach, predetermined cutoff, data/source hashes, runtime versions. |
| `validation_oof.csv` | Eligible training observations, fold assignment, truth and out-of-fold probabilities for the four locked configurations. |
| `test_metrics.csv`, `results.json` | Endpoint test table, final feature lists and selected validation scores. |
| `test_predictions.csv`, `test_errors.csv` | All four predictions for each official engine and every FP/FN. |
| `history_effects.csv` | Paired F1 changes, directional disagreement counts and bootstrap intervals. |
| `test_rul_bands.csv`, `error_summary.json` | Post-prediction error inspection by remaining-life band, lists of missed/false warnings and a trivial reference. |

This evaluates endpoint classification on truncated simulated trajectories. It does not measure first-warning lead time, repeated operational alarms, or performance on actual aircraft, other operating conditions or fault types. Removing IDs alone would not prevent leakage: the full training/validation split is by engine, and no rolling feature crosses an engine boundary.
