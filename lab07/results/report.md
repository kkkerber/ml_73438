# Lab 07 - Compression: pruning and distillation

Student: Valeriia Khapilina, 73438.

## 1. Goal and experimental protocol

Compare a large CNN, magnitude-pruned copies, physically smaller filter-pruned CNNs,
and a compact CNN trained with and without a teacher. Accuracy, storage, actual CPU
latency, arithmetic counts and energy assumptions are reported separately.

Fashion-MNIST uses all 60,000 original training images: a fixed seed-73438 split
of 55,000 training and 5,000 validation images. All 10,000 official test images are
held out. Inputs are float32, normalized as `(pixel/255 - 0.5)/0.5`.
Split indices are saved in `split_indices.npy`. Preloaded tensors remove repeated
PIL decoding. There is no augmentation and no test-set tuning.

The teacher and both students train for 6 epochs, Adam, initial learning rate 0.001,
cosine decay, batch size 256. Fine-tuning uses exactly 3 epochs at initial learning
rate 0.0002 with cosine decay. Each reported checkpoint is chosen by validation
accuracy within its allotted epochs. All recipes were fixed before testing.
No additional hyperparameter search was performed. Results are one seed, not
confidence intervals or evidence of statistical significance.

CPU: macOS-27.2.1-arm64-arm-64bit; Python 3.11.8, PyTorch 2.3.1,
4 intra-op threads, 1 inter-op thread. CUDA and MPS are unavailable
in this execution environment. Run configuration and environment are saved in JSON.

## 2. Oversized baseline

Architecture: Conv(1,16,3,pad=1) -> ReLU -> MaxPool(2) ->
Conv(16,32,3,pad=1) -> ReLU -> MaxPool(2) -> Flatten(1568) ->
Linear(1568,640) -> ReLU -> Linear(640,10).
There are **1,015,370 parameters**, approximately one million.
Baseline test accuracy is **90.18%**, dense storage is
**4.064 MB**, and batch-1 latency is
**0.188 ms**. MB means decimal bytes / 1,000,000.

## 3. Magnitude pruning and fixed masks

Only Conv/Linear weights are eligible; biases stay dense. Global pruning ranks
all eligible weights jointly by absolute value. Layer-wise pruning ranks each
layer separately. Exactly round(sparsity * eligible_count) weights are masked;
stable sorting resolves ties. Targets are 0, 25, 50, 75, 90 and 95 percent.
Sparsity denominators in the results are eligible weights, not biases.

Every nonzero pruning target starts independently from the same trained teacher,
not from the preceding pruning experiment. Effective weights are zeroed before
fine-tuning. Gradients are masked, and masks are reapplied after every Adam step,
so pruned connections cannot regrow. Saved masks and checkpoints allow inspection.
The 0% global and layer-wise experiments are identical; one shared 3-epoch
`unpruned_finetuned` control is used on both curves. This controls for the extra
training budget. Its test accuracy is 90.67%.

The highest-validation unstructured configuration is `layerwise_25`,
with test accuracy 90.50% and dense batch-1 latency
0.183 ms. Per-layer sparsities are in `layer_sparsity.csv`.

## 4. Structured pruning

Rank each original convolution's output filters by the L2 norm of all its weights.
Remove round(fraction * filter_count) filters at targets 10%, 25%, and 50%.
Rounding means actual counts need not equal the nominal percentage exactly.
Selections are made from the original teacher, independently for each layer.
Physically rebuild both convolutions, slice conv2 input channels consistently,
and slice the matching 49-column channel blocks in the first linear layer.
Keep the 640 hidden units and 10 output classes, then fine-tune for 3 epochs.
`selection.json` records retained filters; tests compare the rebuilt network's
output with an equivalent full-size network with removed channels zeroed.

Actual filter counts after rounding:

| Target removed % | Conv1 kept / original | Conv2 kept / original |
| --- | --- | --- |
| 10 | 14 / 16 | 29 / 32 |
| 25 | 12 / 16 | 24 / 32 |
| 50 | 8 / 16 | 16 / 32 |

Filter removal percentage and weight sparsity are different quantities. The
structured checkpoints have dense smaller tensors, so their stored weight
sparsity is normally zero. The second plot uses percentage of filters removed.

![Accuracy versus pruning level](figures/sparsity_curves.png)

## 5. Storage and honest latency analysis

`dense_state.pt` stores every state-dictionary value, including zeros.
`sparse_state.pt` reshapes each weight tensor to a 2D matrix, stores it as CSR
(values, row pointers and column indices), and stores biases densely with shape
metadata. Both exclude optimizer state and masks. Every sparse file is reloaded
and checked for an exact dense-value round trip. Index overhead can make CSR
larger than dense storage at low sparsity. These are actual file sizes, including
serialization metadata, not just parameter-count estimates.

**CSR is used for storage only.** All timed models execute ordinary dense Conv2d
and Linear kernels. Unstructured zeros retain the same tensor dimensions and
the same dense arithmetic workload, so a smaller sparse file does not establish
faster inference. Irregular sparse execution additionally needs appropriate
kernels and hardware, and has indexing overhead. Structured surgery changes the
operation dimensions and can reduce real dense-kernel work.

Timings use CPU-resident synthetic inputs, `eval()` and inference mode; 20 warm-up
calls, followed by `torch.utils.benchmark.Timer.blocked_autorange` with at least
0.5 seconds per model/batch and 4 threads. After every model has finished training,
repeat all timings in 3 independently shuffled rounds with no intervening training.
Report the median of the three round medians for batch 1 and batch 128.
`latency_rounds.csv` records every round's medians, within-round IQR, block counts
and calls/block. `summary.csv` also includes the min/max of the round medians.
The timed boundary is forward inference only: it excludes preprocessing, disk
loading, training, teacher inference and sparse-to-dense restoration. Batch-128
latency is for the whole batch; divide by 128 for amortized time/image.
Models are benchmarked serially in shuffled order, but OS scheduling and host load can still vary.
Small timing differences are not guaranteed speedups.

MAC counts include Conv/Linear weights multiplied by the number of spatial
positions. FLOPs = 2 * MACs under the multiply-plus-add convention. Bias, pooling
and activation operations are excluded. Ideal nonzero MACs assume perfect zero
skipping and are **not executed MAC counts** for these dense kernels.

![Measured file sizes](figures/storage.png)

## 6. Knowledge distillation

Student architecture: Conv(1,8,3) -> pool -> Conv(8,16,3) -> pool ->
Flatten(784) -> Linear(784,120) -> ReLU -> Linear(120,10), with convolution
padding 1 and ReLU before each pool. It has **96,658 parameters**.
The plain and distilled students have exactly the same initial weights, seed,
batch order, optimizer, scheduler and epoch budget. The teacher is the original
baseline, frozen in evaluation mode and evaluated without gradient tracking.

The implementation follows the supplied manual literally:

`L = 0.5 * CE(student_logits, labels) + 0.5 * 4^2 * KL(p_student || p_teacher)`

where `p = softmax(logits/4)`. CE uses unscaled logits. Higher temperature softens
class probabilities; T^2 compensates the temperature-related gradient scale.
KL is computed explicitly as `sum(p_student * (log(p_student)-log(p_teacher)))`,
averaged over the batch. **Direction matters:** the common PyTorch tutorial uses
`KL(p_teacher || p_student)`, whereas this manual specifies the opposite order.
This difference is documented rather than silently changing the requested loss.

Plain student test accuracy: **87.97%**.
Distilled student test accuracy: **87.32%**.
Distillation changes test accuracy by **-0.65 percentage points** in this run.
Distillation does not guarantee improvement. Both students have the same size
and inference architecture, so any measured latency difference is timing
variation rather than an architectural benefit from distillation itself.
The teacher is discarded at deployment. Distillation training takes
87.8 s versus 72.1 s for plain
training (these procedure times include validation; teacher pretraining is extra).

![Validation learning curves](figures/learning_curves.png)

## 7. Complete measured comparison

| Model | Test acc % | Params / nonzero | Weight zeros % | Dense / CSR MB | B1 median ms | B128 median ms | Dense MMAC | Ideal nonzero MMAC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 90.18 | 1,015,370 / 1,015,370 | 0.00 | 4.064 / 12.190 | 0.188 | 10.159 | 2.026 | 2.026 |
| unpruned_finetuned | 90.67 | 1,015,370 / 1,015,370 | 0.00 | 4.064 / 12.190 | 0.188 | 8.978 | 2.026 | 2.026 |
| global_25 | 90.71 | 1,015,370 / 761,702 | 25.00 | 4.064 / 9.146 | 0.193 | 9.706 | 2.026 | 1.698 |
| global_50 | 90.54 | 1,015,370 / 508,034 | 50.00 | 4.064 / 6.102 | 0.192 | 9.511 | 2.026 | 1.369 |
| global_75 | 90.27 | 1,015,370 / 254,366 | 75.00 | 4.064 / 3.058 | 0.190 | 9.299 | 2.026 | 1.019 |
| global_90 | 89.99 | 1,015,370 / 102,165 | 90.00 | 4.064 / 1.231 | 0.191 | 8.722 | 2.026 | 0.749 |
| global_95 | 89.03 | 1,015,370 / 51,432 | 95.00 | 4.064 / 0.622 | 0.196 | 9.395 | 2.026 | 0.602 |
| layerwise_25 | 90.50 | 1,015,370 / 761,702 | 25.00 | 4.064 / 9.146 | 0.183 | 8.710 | 2.026 | 1.519 |
| layerwise_50 | 90.13 | 1,015,370 / 508,034 | 50.00 | 4.064 / 6.102 | 0.197 | 9.287 | 2.026 | 1.013 |
| layerwise_75 | 88.69 | 1,015,370 / 254,366 | 75.00 | 4.064 / 3.058 | 0.193 | 9.041 | 2.026 | 0.506 |
| layerwise_90 | 78.85 | 1,015,370 / 102,165 | 90.00 | 4.064 / 1.231 | 0.203 | 9.374 | 2.026 | 0.202 |
| layerwise_95 | 71.77 | 1,015,370 / 51,431 | 95.00 | 4.064 / 0.622 | 0.190 | 9.292 | 2.026 | 0.101 |
| structured_10 | 90.49 | 920,313 / 920,313 | 0.00 | 3.684 / 11.049 | 0.184 | 7.986 | 1.731 | 1.731 |
| structured_25 | 90.14 | 762,426 / 762,426 | 0.00 | 3.053 / 9.154 | 0.188 | 6.404 | 1.352 | 1.352 |
| structured_50 | 89.12 | 510,058 / 510,058 | 0.00 | 2.043 / 6.126 | 0.142 | 4.357 | 0.790 | 0.790 |
| student_plain | 87.97 | 96,658 / 96,658 | 0.00 | 0.390 / 1.165 | 0.126 | 4.228 | 0.378 | 0.378 |
| student_distilled | 87.32 | 96,658 / 96,658 | 0.00 | 0.390 / 1.165 | 0.125 | 4.186 | 0.378 | 0.378 |

The standalone baseline receives 6 epochs; the pruning and 0% control recipes
also require 3 extra epochs. `training_seconds` in per-run summaries is the
current training procedure only, including its validation passes and excluding
initial teacher training for derived runs and final benchmarking/serialization.
`training_history.csv` preserves all epoch measurements.

![Accuracy and CPU latency](figures/accuracy_latency.png)

## 8. Efficiency pillars: data, model, compute and energy

| Model | Data: train / val / test | Model: accuracy % | Model: dense / CSR MB | Compute: MMAC | Compute: B1 ms | Energy: estimated mJ/query @20 W |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | 55k / 5k / 10k | 90.18 | 4.064 / 12.190 | 2.026 | 0.188 | 3.77 |
| unpruned_finetuned | 55k / 5k / 10k | 90.67 | 4.064 / 12.190 | 2.026 | 0.188 | 3.77 |
| global_25 | 55k / 5k / 10k | 90.71 | 4.064 / 9.146 | 2.026 | 0.193 | 3.87 |
| global_50 | 55k / 5k / 10k | 90.54 | 4.064 / 6.102 | 2.026 | 0.192 | 3.84 |
| global_75 | 55k / 5k / 10k | 90.27 | 4.064 / 3.058 | 2.026 | 0.190 | 3.81 |
| global_90 | 55k / 5k / 10k | 89.99 | 4.064 / 1.231 | 2.026 | 0.191 | 3.82 |
| global_95 | 55k / 5k / 10k | 89.03 | 4.064 / 0.622 | 2.026 | 0.196 | 3.91 |
| layerwise_25 | 55k / 5k / 10k | 90.50 | 4.064 / 9.146 | 2.026 | 0.183 | 3.66 |
| layerwise_50 | 55k / 5k / 10k | 90.13 | 4.064 / 6.102 | 2.026 | 0.197 | 3.93 |
| layerwise_75 | 55k / 5k / 10k | 88.69 | 4.064 / 3.058 | 2.026 | 0.193 | 3.87 |
| layerwise_90 | 55k / 5k / 10k | 78.85 | 4.064 / 1.231 | 2.026 | 0.203 | 4.05 |
| layerwise_95 | 55k / 5k / 10k | 71.77 | 4.064 / 0.622 | 2.026 | 0.190 | 3.80 |
| structured_10 | 55k / 5k / 10k | 90.49 | 3.684 / 11.049 | 1.731 | 0.184 | 3.68 |
| structured_25 | 55k / 5k / 10k | 90.14 | 3.053 / 9.154 | 1.352 | 0.188 | 3.75 |
| structured_50 | 55k / 5k / 10k | 89.12 | 2.043 / 6.126 | 0.790 | 0.142 | 2.84 |
| student_plain | 55k / 5k / 10k | 87.97 | 0.390 / 1.165 | 0.378 | 0.126 | 2.52 |
| student_distilled | 55k / 5k / 10k | 87.32 | 0.390 / 1.165 | 0.378 | 0.125 | 2.50 |

All methods use the same labeled data. Distillation adds teacher probability
targets but no new images or manual labels. Pruning reduces nonzero parameters;
physical filter removal and student architecture also reduce dense arithmetic.

**Energy values are estimates, not measurements.** Hardware power telemetry is
unavailable in this environment. The table assumes constant 20 W over the timed
batch-1 inference boundary: E = P * latency. `summary.csv` additionally includes
10 W and 40 W scenarios; their estimates are half and double the 20 W values.
These assumptions do not establish actual CPU/device energy savings, do not
separate idle power, and do not include training, data movement outside the
timed boundary, cooling or teacher pretraining. Fewer FLOPs or lower latency alone
cannot prove lower measured energy. Report energy as unavailable if an assessment
requires direct power measurements. Training/compression costs should be
amortized over the number of deployment queries before claiming lifecycle savings.

## 9. Conclusion

The large baseline reaches 90.18% test accuracy. The smaller
plain and distilled students use 10.50 times
fewer parameters and have the same deployment architecture as each other.
The measured distillation effect is -0.65 percentage points; this is a
single-seed observation, not a universal advantage or disadvantage.

The fastest measured structured configuration is `structured_50`:
89.12% accuracy, 0.142 ms,
and 1.33x baseline batch-1 speed.
Its accuracy change from the original baseline is
-1.06 percentage points.
Unstructured sparsity primarily changes storage potential here; it does not
remove work from the dense CPU kernels. A deployment choice must consider the
required accuracy, supported storage/runtime, actual hardware latency and
training budget together. There is no single best model for every constraint.

## 10. Verification and references

Four unit tests verify exact pruning budgets/fixed zeros after Adam updates,
channel-surgery equivalence, the requested KL direction and teacher detachment,
and sparse checkpoint round trips. `verification.json` records a final audit of
all 17 checkpoints, their epoch budgets, three timing rounds, and the disjoint split.
Each experiment also checks masked zeros
after fine-tuning and validates serialized CSR values. All models and masks,
histories, selections and per-run summaries are saved under `runs/`.

- Assigned source: Lab Manual, Lab 7: Compression: pruning and distillation.
- [Reddi, Introduction to Machine Learning Systems](https://www.mlsysbook.ai/assets/downloads/Machine-Learning-Systems.pdf), assigned Efficient AI and model optimization/compression sections. Online editions can use different numbering.
- [PyTorch pruning tutorial](https://docs.pytorch.org/tutorials/intermediate/pruning_tutorial.html): masking mechanisms.
- [PyTorch distillation tutorial](https://docs.pytorch.org/tutorials/beginner/knowledge_distillation_tutorial.html): teacher-student setup and temperature; note the KL-direction difference above.
