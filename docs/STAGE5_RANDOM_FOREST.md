# Stage 5: Random Forest extension

## Purpose and decision rule

Random Forest was added after the professor suggested testing an ensemble classifier. The extension preserves the completed Decision Tree/kNN experiment and asks:

> Does a Random Forest improve difficult-class detection and stability using the same five-versus-seven feature design?

The four configurations remain `F5`, `F5_PROTO`, `F5_STATE`, and `F7`. No target, address, port, timestamp, identifier, or unlisted column is admitted.

Model/configuration conclusions must be based on validation and the prespecified experiment—not on repeatedly choosing whichever configuration looks best on the already-examined test set.

## Prespecified model

The initial Random Forest comparison deliberately avoids tuning so that algorithm and feature effects remain interpretable:

| Parameter | Value |
|---|---|
| Trees | 300 |
| Criterion | Gini |
| `max_features` | `sqrt` |
| Maximum depth | Unrestricted |
| Minimum samples per leaf | 1 |
| Bootstrap | Enabled |
| Class weighting | None |
| Random seed | 42 |
| Parallel jobs in saved run | 1 |

Numeric fields use train-only median imputation. Augmented configurations use train-only most-frequent categorical imputation followed by dense one-hot encoding with unknown categories ignored. Forests do not use the kNN `log1p`/scaling branch because tree splits do not require feature scaling.

The absence of class weighting is intentional for the initial fair comparison. A later weighted forest would be a separately labelled, validation-only tuning study.

## Fixed-split protocol

`src/11_random_forest_ablation.py` fits all four forests on the unchanged 140,812 training rows and predicts validation before test. All settings and model metadata are written to `random_forest_frozen_settings.json` before the script makes one exploratory test prediction per configuration.

Outputs are isolated under:

- `results/stage5_random_forest/`
- `models/stage5_random_forest/`
- `figures/stage5_random_forest/`

Stage 1-4 hashes are captured before and after the run. The experiment refuses to overwrite a completed manifest unless `--force` is given explicitly.

## Validation results

| Configuration | Accuracy | Macro-F1 | MITM recall | Normal-to-attack FPR |
|---|---:|---:|---:|---:|
| F5 | 97.68% | 94.80% | 76.51% | 0.95% |
| F5_PROTO | **97.82%** | **95.07%** | **79.19%** | 0.60% |
| F5_STATE | 94.27% | 90.19% | 75.17% | 0.65% |
| F7 | 94.35% | 90.47% | 78.52% | **0.52%** |

Under a validation-led selection rule, **Random Forest F5_PROTO is the primary recommended candidate**. It has the best validation accuracy, macro-F1, and MITM recall, while retaining a low false-alarm rate.

## Exploratory fixed-test results

| Configuration | Accuracy | Macro-F1 | MITM precision | MITM recall | Ransomware recall | XSS recall | Normal false alarms |
|---|---:|---:|---:|---:|---:|---:|---:|
| F5 | 93.35% | 90.71% | 68.15% | 71.81% | 72.64% | 84.72% | 476 |
| F5_PROTO | 97.34% | 94.21% | 70.25% | 74.50% | 98.24% | 85.19% | **39** |
| F5_STATE | 95.92% | 93.39% | 69.94% | **76.51%** | 97.72% | 86.07% | 420 |
| F7 | **97.65%** | **94.56%** | 69.81% | 74.50% | **100.00%** | **86.18%** | 40 |

F7 is the strongest balanced result on this particular test split, but switching the recommendation from F5_PROTO to F7 because of that result would be test-led selection. F5_STATE has the highest test MITM recall, but its 420 false alarms make it a poor balanced choice.

Compared with Decision Tree F7, Random Forest F7 improves macro-F1 by 0.71 percentage points and MITM recall by 6.04 points while preserving 100% ransomware recall. Compared with Decision Tree F5_PROTO, Random Forest F5_PROTO improves macro-F1 by 0.61 points and MITM recall by 2.68 points.

## Efficiency and complexity

All twelve pipelines were timed together using the same 24,831-row fixed-test batch, one warm-up, and five measured repetitions.

| Model family | Approximate median inference range (ms/1,000 rows) | Approximate saved model size |
|---|---:|---:|
| Decision Tree | 0.06–0.24 | 0.09–0.10 MB |
| Random Forest | 8.60–9.17 | 25–26 MB |
| kNN | 12.40–37.45 | 1.2–2.6 MB |

Random Forest is much larger and slower than one tree, but its inference was faster than kNN in this same-session benchmark. The forest training runs took approximately 10–13 seconds each on this environment.

## What the added features contribute

Grouped impurity importance in F7 assigns approximately:

- 29.0% to `src_ip_bytes`;
- 23.7% to `conn_state`;
- 15.0% to `duration`;
- 8.0% to `proto`.

This supports the interpretation that connection state supplies substantial context and protocol supplies smaller complementary information. Impurity importance is descriptive, can favor fields with more split opportunities, and is not causal evidence.

## Ten-seed matched sensitivity

Within every seed, F5 and all augmented forests use identical train/validation/test rows. Mean paired recall changes versus F5 were:

| Configuration | MITM | Ransomware | XSS |
|---|---:|---:|---:|
| F5_PROTO | +2.65 pp | +24.27 pp | +0.14 pp |
| F5_STATE | +1.54 pp | +25.93 pp | +9.11 pp |
| F7 | +2.26 pp | +36.57 pp | +9.15 pp |

F5_PROTO is the most consistent conservative augmentation: ransomware recall improved in every seed (minimum +2.01 points), while its MITM and XSS deltas stayed comparatively narrow. F7 has the largest mean ransomware/XSS improvement but also severe split sensitivity, including a -66.14-point ransomware delta for one seed.

These overlapping-observation runs measure split sensitivity, not external generalization.

## Final recommendation

1. Use **Random Forest F5_PROTO** as the validation-selected primary candidate.
2. Present **Random Forest F7** as the strongest exploratory fixed-test configuration and a secondary candidate, not as a test-selected replacement.
3. Do not select F5_STATE solely for its test MITM recall because its false-alarm cost is high.
4. Freeze these models. The next meaningful experiment is evaluation on an independent temporal, device, or network-environment holdout.
5. If the professor requests class weighting or hyperparameter tuning, run it as a new validation-only experiment and compare against this untuned prespecified forest.

## Verification

- 28 combined Stage 4/5 automated tests pass.
- The original saved-output check still passes.
- Dataset, fixed split, Stage 1-3 metrics/models, Stage 4 metrics/predictions/models, and Stage 4 figure-provenance hashes are unchanged.
- All Random Forest summary and class-wise metrics were independently recomputed from 198,648 saved row-level predictions.
- Every Stage 5 figure has a companion plotted-data CSV and checksum-based source provenance.

## Reproducible commands

```bash
python src/11_random_forest_ablation.py
python src/12_random_forest_evaluation.py
python src/14_random_forest_split_stability.py --seeds 42 --output-dir /tmp/stage5-rf-one-seed
python src/14_random_forest_split_stability.py --seeds 42,7,17,23,29,41,73,101,202,313
python src/13_random_forest_visualizations.py
python -m pytest -q tests/test_stage5_random_forest.py
python -m pytest -q tests/test_stage4.py
python tests/check_saved_outputs.py
```
