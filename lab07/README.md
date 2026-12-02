# Lab 7 - Compression: pruning and distillation

Student: Valeriia Khapilina, 73438.

Run from the repository root with the existing environment:

```bash
.venv/bin/python -m pip install -r lab07/requirements.txt
.venv/bin/python -m unittest discover -s lab07/src -p 'test_*.py' -v
.venv/bin/python lab07/src/compression.py --epochs 6 --threads 4
.venv/bin/python lab07/src/benchmark.py
.venv/bin/python lab07/src/report.py
```

Fashion-MNIST is reused from `data/FashionMNIST`. Add `--download` on the first
run if the data are missing. Full data: 55k train, 5k validation, 10k test.
Experiments run serially on CPU. Keep other heavy workloads stopped when measuring.
Completed runs are reused; an interrupted unfinished run trains again from its
original starting point. Configuration changes are rejected when results exist.
For a full independent repeat, move `lab07/results` aside before running.

## Artifacts

- `results/report.md`: complete English report, following the other labs.
- `results/summary.csv`: raw accuracy, parameter/storage/latency/compute metrics.
- `results/efficiency_pillars.csv`: data, model, compute and estimated energy.
- `results/comparison.csv`: compact formatted comparison.
- `results/sparsity_curves.csv`, `layer_sparsity.csv`, `training_history.csv`.
- `results/latency_rounds.csv`: three shuffled benchmark rounds after all training;
  `initial_summary.csv` preserves the earlier timing passes for comparison.
- `results/figures/`: pruning curves, storage, latency/accuracy and learning curves.
- `results/runs/*/`: trusted local models, masks, dense/CSR states, histories,
  training metadata and summaries; retained filter indices for structured pruning.
- `results/config.json`, `environment.json`, `split_indices.npy`.
- `results/verification.json`: final checks of all completed artifacts.
- `results/defense_ru.md`: explanation and short answers for the oral defense.

The shared zero-pruning control represents both global and layer-wise 0%.
All 13 nonzero pruning recipes start independently from the same teacher and
fine-tune for exactly 3 epochs. Structured pruning rebuilds smaller layers.
Distillation uses T=4, alpha=0.5 and **KL(student || teacher)** exactly as written
in the manual. This differs from the common PyTorch tutorial's KL direction.

Sparse checkpoints demonstrate storage only; inference uses dense CPU kernels.
Hardware energy could not be measured. Explicit 10/20/40 W scenarios are estimates
and must not be presented as measured energy consumption.
