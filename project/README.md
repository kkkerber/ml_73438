# Individual project milestone: cognitive workload

**Student:** Valeriia Khapilina, 73438

**Approved title:** Lightweight Multimodal Cognitive Workload Estimation Using Neural Networks

This milestone contains a real SWELL-KW data pipeline, one trained lightweight
FP32 MLP, and `results/metrics.json`. The model estimates **P(High workload)**
from physiological and computer-interaction features. Percentage output is an
uncalibrated probability estimate, not a percentage of brain capacity.

## Reproduce

From the repository root, using Python 3.11:

```bash
.venv/bin/python -m pip install -r project/requirements.txt
.venv/bin/python project/src/main.py --download
.venv/bin/python -m pytest project/tests -q
.venv/bin/python project/src/verify.py
```

The first training command downloads only six small official source/documentation
files (about 1.3 MB), not the multi-gigabyte raw archive. Downloads are verified
against pinned SHA256 values in `sources.json`; altered files stop the run.
On subsequent runs omit `--download` to require existing source files. Paths
resolve relative to `project`, so the scripts also work from PyCharm or another
working directory. `main.py` regenerates baseline results in `project/results`;
use `--output /path/to/another/directory` to keep an independent run.

Raw data are ignored by Git. Network access is required for a fresh checkout.
All training and inference are local on CPU. Only load trusted local
`preprocessor.joblib` files: joblib deserialization can execute code.

## Dataset and provenance

Source: [SWELL-KW, DOI 10.17026/DANS-X55-69ZP](https://doi.org/10.17026/DANS-X55-69ZP),
DANS version 4.1. Attribution and data reuse terms are in `DATA_LICENSE.md`.
The pipeline uses the official per-minute physiology and computer-interaction
tables and the official block questionnaires. It does not use a third-party
HRV-only repackaging or treat stressor conditions as workload labels.

The 17 inputs are HR, RMSSD (the selected HRV measure), SCL, seven mouse counters/
distance features and seven keyboard features. Participant IDs, time, block,
experimental condition, questionnaire answers, application counters, facial
expressions and posture are not model inputs. Source units are retained; the
code does not infer clinical SCL units or convert exported RSME values to the
printed questionnaire scale.

The pipeline follows the Lab 4 approach:

1. Load and checksum immutable source files; validate columns, IDs, numeric
   values, condition/block annotations and unique participant/minute keys.
2. Convert physiology `999` markers to missing. Convert computer rows with all
   selected features equal to `999` to missing; preserve isolated legitimate
   computer counts of 999. Treat the two `#VALUE!` mouse-distance cells as missing.
3. Repair seven truncated physiology timestamps by restoring trailing zeros.
   Every repaired time must match a full timestamp in the computer table.
   Join the two modalities one-to-one and verify block/condition consistency.
4. Exclude 451 relaxation minutes, which do not have corresponding work-block
   questionnaires, and 22 work minutes with **all** selected features missing.
   This fixed eligibility rule runs before splitting, independently of labels.
   Partial missingness is retained. Every excluded row is recorded in the audit.
5. Join real self-reports by participant, block and condition. Exclude blank
   spreadsheet rows and the SP/MP pilot questionnaire entries. Retain all 25
   numbered participants and all 75 work blocks: **2,667 eligible minutes**.
6. Split by participant with seed 42: **15 train / 5 validation / 5 test**.
   All minutes from a person stay in one split. No seed search or test-based
   split selection is performed.
7. Learn the label cutoff from **45 training-block RSME ratings**, with one vote
   per block, not one vote per minute. High means `MentalEffort >= 5.8`, Low
   otherwise. Apply the saved cutoff to validation/test without refitting.
8. Fit median imputation, 1st/99th percentile clipping and standardization on
   **training features only**. Validation/test receive transforms only. Source
   tables are never modified. The processed CSV has a recorded SHA256.

Distinct minute observations are not deleted just because their feature values
match. Observation identity is participant plus timestamp; duplicated identities
stop the pipeline instead of being silently dropped.

## Label interpretation

RSME `MentalEffort` is the primary target because it directly asks about mental
effort. A training-block median defines a reproducible **relative** binary
workload proxy; 5.8 is not a validated clinical cutoff. All minutes in a block
inherit its one retrospective questionnaire answer. Therefore there are 75
labelled blocks, not 2,667 independent self-reports.

NASA-TLX is retained as a descriptive consistency check. The audit computes an
**unweighted** mean of its six raw subscales; raw `Performance` is oriented from
Good to Poor in the original booklet, whereas `Performance(recoded)` reverses
that direction. This audit score is not the weighted NASA-TLX and does not
choose labels, settings or input features. Agreement with RSME binary labels is
68% over all 75 blocks, illustrating that the two measures are not interchangeable.

## Trained baseline and actual results

One fixed architecture: **17 -> 32 -> 16 -> 2**, ReLU hidden activations,
**1,138 trainable parameters**, FP32. Adam, lr=0.001, weight decay=0.0001,
batch 64, at most 150 epochs, early-stopping patience 20. The checkpoint uses the
highest validation macro-F1, with lower validation log-loss breaking ties.
The selected epoch is 8; training stops at epoch 28. Decision threshold is fixed
at 0.5. No probability calibration or test-based threshold tuning is performed.

| Split | Participants | Eligible minutes | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: | ---: |
| Train | 15 | 1,605 | 0.6704 | 0.6688 |
| Validation | 5 | 528 | 0.6970 | 0.6925 |
| Test | 5 | 534 | 0.4888 | 0.4674 |

The training-majority reference has test macro-F1 0.3154. The MLP exceeds this
reference but **does not reach the preliminary 0.75 macro-F1 target**. Its test
ROC-AUC is 0.4165, so the baseline does not yet demonstrate reliable
cross-participant ranking. Scores are reported without changing the split or
target in response to test performance.

As a secondary descriptive view, averaging probabilities within each held-out
work block gives accuracy 0.6000 and macro-F1 0.5833 over 15 blocks. The primary
reported result remains minute-level test macro-F1 0.4674.

The initial CPU benchmark used 100 warm-up requests per timing scope and 1,000
measured requests at batch 1, with one PyTorch thread. Model plus preprocessor
and schema/label metadata occupy about **17.5 kB** (runtime excluded). The initial
preprocessing-plus-model p95 was about **4.5 ms**. Current exact timings and
hardware/software details are in `results/metrics.json` and `environment.json`;
timings vary between runs. Forward-only and preprocessing-plus-forward timings
are separate. Both exclude disk access, CSV parsing, schema validation and row
selection. `latency_samples.csv` retains every measurement.

![Baseline learning curves and test confusion matrix](results/baseline_results.png)

## Batch predictions with percentages

```bash
.venv/bin/python project/src/predict.py \
  --input project/results/example_input.csv \
  --output /private/tmp/workload_predictions.csv
```

Input must contain the 17 canonical, unscaled numeric feature columns from
`results/feature_schema.json`. Empty/NaN values are allowed for partial
missingness. Convert raw-source sentinels through ingestion first; a row with
all modalities missing is rejected. Other columns are copied to the output but
never used as model inputs. Output adds `probability_high`,
`probability_high_percent` and a Low/High prediction. No manual text entry or
connection to a wearable is required for this milestone. `verify.py` creates
the example CSV from eight held-out observations.

## Milestone files

- `src/ingestion.py`, `dataset.py`, `preprocessing.py`: pipeline and quality checks.
- `src/model.py`, `main.py`: baseline training, selection, evaluation, timing.
- `src/predict.py`: inference from saved artifacts and percentage output.
- `src/verify.py`: independent source/split/preprocessor/model/metric verification.
- `tests/test_pipeline.py`: leakage, schema, timestamp and missing-input checks.
- `results/baseline_fp32.pt`, `preprocessor.joblib`, `feature_schema.json`,
  `label_policy.json`: saved inference artifacts.
- **`results/metrics.json`**: actual model quality, confusion matrices, latency,
  storage, target checks and explicit milestone limitations.
- `results/validation_report.json`, `source_manifest.json`, `split_report.json`,
  `split_assignments.csv`, `block_labels.csv`: data and label evidence.
- `results/predictions.csv`, `block_predictions.csv`,
  `test_participant_metrics.csv`, `training_history.csv`: raw results.
- `results/verification.json`, `artifact_manifest.json`: verification and hashes.
- `results/reproducibility_check.json`: independent fresh-process repeat with
  bitwise-identical weights, identical learning curves, splits and quality metrics.

## Limits and next stage

This is the requested **trained baseline milestone**, not the completed INT8
study. Quantization, calibrated probabilities and real-time sensor integration
are not claimed. There is one fixed participant split and one model seed.
Minute observations within a block are correlated; treating them as independent
would overstate statistical evidence. HR/RMSSD are missing for more than half of
the eligible minutes, and inter-person differences may limit generalization.
These are plausible explanations to investigate, not experimentally established
causes of this baseline's errors. Since this test set has now been evaluated,
future tuning should use only training/validation participants, and repeated
use of this test must be disclosed in the final report.

Next planned milestone: document improvements using training/validation only,
then compare the chosen FP32 model with its post-training INT8 version under
the same input schema and timing protocol, with a target macro-F1 decrease of
no more than 0.03. Preserve this baseline as evidence.
