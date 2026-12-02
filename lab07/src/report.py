"""Generate every table, figure and conclusion from completed measured runs."""
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/lab07-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / 'results'


def md_table(frame):
    # Avoid an optional dependency on tabulate.
    rows = [[str(x) for x in row] for row in frame.itertuples(index=False, name=None)]
    return '\n'.join(['| ' + ' | '.join(frame.columns) + ' |',
                      '| ' + ' | '.join(['---'] * len(frame.columns)) + ' |'] +
                     ['| ' + ' | '.join(row) + ' |' for row in rows])


def main():
    df = pd.read_csv(OUT / 'summary.csv')
    if len(df) != 17 or df.name.nunique() != 17:
        raise RuntimeError('Expected 17 completed runs: baseline, control, 10 unstructured, 3 structured, 2 students.')
    if 'benchmark_rounds' not in df or not (df.benchmark_rounds == 3).all():
        raise RuntimeError('Run benchmark.py before generating the final report.')
    config = json.loads((OUT / 'config.json').read_text())
    base = df.set_index('name').loc['baseline']
    control = df.set_index('name').loc['unpruned_finetuned']
    plain = df.set_index('name').loc['student_plain']
    distilled = df.set_index('name').loc['student_distilled']
    structured = df[df.method == 'structured'].sort_values('target')
    env = json.loads((OUT / 'environment.json').read_text())
    figdir = OUT / 'figures'
    figdir.mkdir(exist_ok=True)
    plt.rcParams.update({'figure.dpi': 140, 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.alpha': .2, 'font.size': 10})

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    curve_rows = []
    for method, label in [('global', 'Global weights'), ('layerwise', 'Layer-wise weights')]:
        subset = df[df.method == method].sort_values('target')
        x = [0, *(subset.target * 100).tolist()]
        y = [control.test_accuracy * 100, *(subset.test_accuracy * 100).tolist()]
        axes[0].plot(x, y, 'o-', label=label)
        for target, acc in zip(x, y):
            curve_rows.append(dict(method=method, target_percent=target, test_accuracy_percent=acc))
    axes[0].set(xlabel='Target weight sparsity (%)', ylabel='Test accuracy (%)', title='Unstructured pruning + 3 fine-tuning epochs')
    axes[0].legend()
    axes[1].plot([0, *(structured.target * 100)], [control.test_accuracy * 100, *(structured.test_accuracy * 100)], 'o-', label='Physical filter removal')
    for row in structured.itertuples():
        curve_rows.append(dict(method='structured', target_percent=row.target * 100, test_accuracy_percent=row.test_accuracy * 100))
    axes[1].set(xlabel='Target fraction of filters removed per conv layer (%)', ylabel='Test accuracy (%)', title='Structured pruning + 3 fine-tuning epochs')
    axes[1].legend()
    fig.savefig(figdir / 'sparsity_curves.png')
    plt.close(fig)
    pd.DataFrame(curve_rows).to_csv(OUT / 'sparsity_curves.csv', index=False)

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for method, label in [('global', 'Global CSR'), ('layerwise', 'Layer-wise CSR')]:
        subset = df[df.method == method].sort_values('target')
        style = dict(marker='s', linestyle='--', markersize=8, markerfacecolor='none') if method == 'global' else dict(marker='o', linestyle='-', markersize=4)
        ax.plot([0, *(subset.target * 100)], [control.sparse_bytes / 1e6, *(subset.sparse_bytes / 1e6)], label=label, **style)
    ax.axhline(base.dense_bytes / 1e6, color='black', linestyle='--', label='Dense checkpoint (same shapes)')
    ax.set(xlabel='Target weight sparsity (%)', ylabel='Serialized file size (decimal MB)', title='Storage savings include index overhead')
    ax.legend()
    fig.savefig(figdir / 'storage.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5), constrained_layout=True)
    for method, subset in df.groupby('method', sort=False):
        ax.scatter(subset.latency_b1_ms, subset.test_accuracy * 100, label=method, s=50)
    offsets = {'baseline': (20, -35), 'structured_10': (-80, 28),
               'structured_25': (30, -15), 'structured_50': (8, 6),
               'student_plain': (10, 8), 'student_distilled': (10, -13)}
    for row in df[df.method.isin(['baseline', 'structured', 'student_plain', 'student_distilled'])].itertuples():
        ax.annotate(row.name.replace('student_', ''), (row.latency_b1_ms, row.test_accuracy * 100),
                    xytext=offsets[row.name], textcoords='offset points', fontsize=8,
                    arrowprops=dict(arrowstyle='-', color='0.5', linewidth=.6))
    ax.set_ylim(top=df.test_accuracy.max() * 100 + 2)
    ax.set(xlabel='CPU batch-1 median latency (ms)', ylabel='Test accuracy (%)', title='Measured accuracy / latency trade-offs')
    ax.legend(fontsize=8, loc='best')
    fig.savefig(figdir / 'accuracy_latency.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for name in ['baseline', 'student_plain', 'student_distilled']:
        history = pd.read_csv(OUT / 'runs' / name / 'history.csv')
        ax.plot(history.epoch, history.val_accuracy * 100, 'o-', label=name)
    ax.set(xlabel='Epoch', ylabel='Validation accuracy (%)', title='Teacher and identically initialized students')
    ax.legend()
    fig.savefig(figdir / 'learning_curves.png')
    plt.close(fig)

    table = pd.DataFrame({
        'Model': df.name,
        'Test acc %': df.test_accuracy.map(lambda x: f'{100*x:.2f}'),
        'Params / nonzero': [f'{int(a):,} / {int(b):,}' for a, b in zip(df.parameters, df.nonzero_parameters)],
        'Weight zeros %': df.weight_sparsity.map(lambda x: f'{100*x:.2f}'),
        'Dense / CSR MB': [f'{a/1e6:.3f} / {b/1e6:.3f}' for a, b in zip(df.dense_bytes, df.sparse_bytes)],
        'B1 median ms': df.latency_b1_ms.map(lambda x: f'{x:.3f}'),
        'B128 median ms': df.latency_b128_ms.map(lambda x: f'{x:.3f}'),
        'Dense MMAC': df.dense_macs.map(lambda x: f'{x/1e6:.3f}'),
        'Ideal nonzero MMAC': df.ideal_nonzero_macs.map(lambda x: f'{x/1e6:.3f}'),
    })
    table.to_csv(OUT / 'comparison.csv', index=False)
    # One table organized by all four efficiency pillars, including all models.
    pillars = pd.DataFrame({
        'Model': df.name,
        'Data: train / val / test': ['55k / 5k / 10k'] * len(df),
        'Model: accuracy %': df.test_accuracy.map(lambda x: f'{100*x:.2f}'),
        'Model: dense / CSR MB': table['Dense / CSR MB'],
        'Compute: MMAC': table['Dense MMAC'],
        'Compute: B1 ms': table['B1 median ms'],
        'Energy: estimated mJ/query @20 W': df.estimated_mj_per_sample_at_20w.map(lambda x: f'{x:.2f}'),
    })
    pillars.to_csv(OUT / 'efficiency_pillars.csv', index=False)
    history_frames = []
    for name in df.name:
        history = pd.read_csv(OUT / 'runs' / name / 'history.csv')
        history.insert(0, 'name', name)
        history_frames.append(history)
    pd.concat(history_frames, ignore_index=True).to_csv(OUT / 'training_history.csv', index=False)
    per_layer = []
    import torch
    for name in df.name:
        checkpoint = torch.load(OUT / 'runs' / name / 'model.pt', weights_only=True)
        for layer, weights in checkpoint['state'].items():
            if layer.endswith('weight'):
                per_layer.append(dict(name=name, layer=layer, shape=str(list(weights.shape)),
                                      weights=weights.numel(), zeros=(weights == 0).sum().item(),
                                      sparsity=(weights == 0).float().mean().item()))
    pd.DataFrame(per_layer).to_csv(OUT / 'layer_sparsity.csv', index=False)

    sparse_best = df[df.method.isin(['global', 'layerwise'])].sort_values('best_val_accuracy', ascending=False).iloc[0]
    fastest_struct = structured.sort_values('latency_b1_ms').iloc[0]
    delta = (distilled.test_accuracy - plain.test_accuracy) * 100
    report = f'''# Lab 07 - Compression: pruning and distillation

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

The teacher and both students train for {config['epochs']} epochs, Adam, initial learning rate 0.001,
cosine decay, batch size 256. Fine-tuning uses exactly 3 epochs at initial learning
rate 0.0002 with cosine decay. Each reported checkpoint is chosen by validation
accuracy within its allotted epochs. All recipes were fixed before testing.
No additional hyperparameter search was performed. Results are one seed, not
confidence intervals or evidence of statistical significance.

CPU: {env['platform']}; Python {env['python']}, PyTorch {env['torch']},
{env['threads']} intra-op threads, 1 inter-op thread. CUDA and MPS are unavailable
in this execution environment. Run configuration and environment are saved in JSON.

## 2. Oversized baseline

Architecture: Conv(1,16,3,pad=1) -> ReLU -> MaxPool(2) ->
Conv(16,32,3,pad=1) -> ReLU -> MaxPool(2) -> Flatten(1568) ->
Linear(1568,640) -> ReLU -> Linear(640,10).
There are **{int(base.parameters):,} parameters**, approximately one million.
Baseline test accuracy is **{base.test_accuracy*100:.2f}%**, dense storage is
**{base.dense_bytes/1e6:.3f} MB**, and batch-1 latency is
**{base.latency_b1_ms:.3f} ms**. MB means decimal bytes / 1,000,000.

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
training budget. Its test accuracy is {control.test_accuracy*100:.2f}%.

The highest-validation unstructured configuration is `{sparse_best['name']}`,
with test accuracy {sparse_best.test_accuracy*100:.2f}% and dense batch-1 latency
{sparse_best.latency_b1_ms:.3f} ms. Per-layer sparsities are in `layer_sparsity.csv`.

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

{md_table(pd.DataFrame([{'Target removed %': f'{r.target*100:.0f}', 'Conv1 kept / original': f"{len(json.loads((OUT / 'runs' / r.name / 'selection.json').read_text())['conv1_kept'])} / 16", 'Conv2 kept / original': f"{len(json.loads((OUT / 'runs' / r.name / 'selection.json').read_text())['conv2_kept'])} / 32"} for r in structured.itertuples()]))}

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
padding 1 and ReLU before each pool. It has **{int(plain.parameters):,} parameters**.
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

Plain student test accuracy: **{plain.test_accuracy*100:.2f}%**.
Distilled student test accuracy: **{distilled.test_accuracy*100:.2f}%**.
Distillation changes test accuracy by **{delta:+.2f} percentage points** in this run.
Distillation does not guarantee improvement. Both students have the same size
and inference architecture, so any measured latency difference is timing
variation rather than an architectural benefit from distillation itself.
The teacher is discarded at deployment. Distillation training takes
{distilled.training_seconds:.1f} s versus {plain.training_seconds:.1f} s for plain
training (these procedure times include validation; teacher pretraining is extra).

![Validation learning curves](figures/learning_curves.png)

## 7. Complete measured comparison

{md_table(table)}

The standalone baseline receives {config['epochs']} epochs; the pruning and 0% control recipes
also require 3 extra epochs. `training_seconds` in per-run summaries is the
current training procedure only, including its validation passes and excluding
initial teacher training for derived runs and final benchmarking/serialization.
`training_history.csv` preserves all epoch measurements.

![Accuracy and CPU latency](figures/accuracy_latency.png)

## 8. Efficiency pillars: data, model, compute and energy

{md_table(pillars)}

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

The large baseline reaches {base.test_accuracy*100:.2f}% test accuracy. The smaller
plain and distilled students use {base.parameters/plain.parameters:.2f} times
fewer parameters and have the same deployment architecture as each other.
The measured distillation effect is {delta:+.2f} percentage points; this is a
single-seed observation, not a universal advantage or disadvantage.

The fastest measured structured configuration is `{fastest_struct['name']}`:
{fastest_struct.test_accuracy*100:.2f}% accuracy, {fastest_struct.latency_b1_ms:.3f} ms,
and {base.latency_b1_ms/fastest_struct.latency_b1_ms:.2f}x baseline batch-1 speed.
Its accuracy change from the original baseline is
{(fastest_struct.test_accuracy-base.test_accuracy)*100:+.2f} percentage points.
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
'''
    (OUT / 'report.md').write_text(report)
    print(f'Generated {OUT / "report.md"} and {len(list(figdir.glob("*.png")))} figures.')


if __name__ == '__main__':
    main()
