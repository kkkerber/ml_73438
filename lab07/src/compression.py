"""Lab 7: reproducible compression experiments on the full Fashion-MNIST dataset."""
import argparse
import copy
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import time

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/lab07-matplotlib')
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.benchmark import Timer
from torchvision.datasets import FashionMNIST

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'lab07/results'
SPARSITIES = [0, .25, .5, .75, .9, .95]
FILTER_FRACTIONS = [.1, .25, .5]
SEED = 73438


class CNN(nn.Module):
    def __init__(self, c1=16, c2=32, hidden=640):
        super().__init__()
        self.shape = dict(c1=c1, c2=c2, hidden=hidden)
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def seed_all(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def pruning_masks(model, sparsity, scope):
    """Exactly round(sparsity*N) smallest magnitudes; biases are excluded."""
    if scope not in ('global', 'layerwise') or not 0 <= sparsity <= 1:
        raise ValueError('Invalid pruning scope or sparsity')
    weights = {n: p for n, p in model.named_parameters() if n.endswith('weight')}
    masks = {n: torch.ones_like(p) for n, p in weights.items()}
    if scope == 'global':
        flat = torch.cat([p.detach().flatten().abs() for p in weights.values()])
        mask = torch.ones_like(flat)
        mask[torch.argsort(flat, stable=True)[:round(sparsity * flat.numel())]] = 0
        offset = 0
        for n, p in weights.items():
            masks[n] = mask[offset:offset + p.numel()].reshape_as(p)
            offset += p.numel()
    else:
        for n, p in weights.items():
            indices = torch.argsort(p.detach().flatten().abs(), stable=True)
            masks[n].view(-1)[indices[:round(sparsity * p.numel())]] = 0
    return masks


@torch.no_grad()
def apply_masks(model, masks):
    for n, p in model.named_parameters():
        if n in masks:
            p.mul_(masks[n])


def structured_prune(model, fraction):
    """Physically remove low-L2 filters and slice every dependent tensor."""
    if not 0 <= fraction < 1:
        raise ValueError('Invalid filter fraction')
    keep = []
    for layer in (model.conv1, model.conv2):
        score = layer.weight.detach().flatten(1).norm(dim=1)
        count = layer.out_channels - round(fraction * layer.out_channels)
        keep.append(torch.argsort(score, stable=True)[-count:].sort().values)
    k1, k2 = keep
    small = CNN(len(k1), len(k2), model.shape['hidden'])
    with torch.no_grad():
        small.conv1.weight.copy_(model.conv1.weight[k1])
        small.conv1.bias.copy_(model.conv1.bias[k1])
        small.conv2.weight.copy_(model.conv2.weight[k2][:, k1])
        small.conv2.bias.copy_(model.conv2.bias[k2])
        # Flatten uses channel-major order, with a contiguous 7x7 block/channel.
        columns = (k2[:, None] * 49 + torch.arange(49)[None, :]).flatten()
        small.fc1.weight.copy_(model.fc1.weight[:, columns])
        small.fc1.bias.copy_(model.fc1.bias)
        small.fc2.load_state_dict(model.fc2.state_dict())
    return small, {'conv1_kept': k1.tolist(), 'conv2_kept': k2.tolist()}


def kd_loss(student, teacher, labels, temperature=4., alpha=.5):
    """Literal lab-manual direction: KL(p_student || p_teacher), NOT reverse KL."""
    log_s = F.log_softmax(student / temperature, dim=1)
    log_t = F.log_softmax(teacher.detach() / temperature, dim=1)
    divergence = (log_s.exp() * (log_s - log_t)).sum(dim=1).mean()
    return alpha * F.cross_entropy(student, labels) + (1 - alpha) * temperature**2 * divergence


def load_data(download=False):
    datasets = [FashionMNIST(ROOT / 'data', train=t, download=download) for t in (True, False)]
    tensors = []
    for dataset in datasets:
        # Same fixed scaling for every experiment. Preload once to exclude PIL overhead.
        x = (dataset.data.float().unsqueeze(1) / 255. - .5) / .5
        tensors.append((x, dataset.targets))
    indices = torch.randperm(60000, generator=torch.Generator().manual_seed(SEED))
    (x, y), test = tensors
    return (x[indices[:55000]], y[indices[:55000]]), (x[indices[55000:]], y[indices[55000:]]), test, indices


@torch.inference_mode()
def evaluate(model, data, batch=512):
    model.eval()
    x, y = data
    correct, loss = 0, 0.
    for start in range(0, len(y), batch):
        logits = model(x[start:start + batch])
        target = y[start:start + batch]
        correct += (logits.argmax(1) == target).sum().item()
        loss += F.cross_entropy(logits, target, reduction='sum').item()
    return {'accuracy': correct / len(y), 'loss': loss / len(y)}


def train(model, data, val, directory, epochs, lr, masks=None, teacher=None, batch=256):
    seed_all()
    directory.mkdir(parents=True, exist_ok=True)
    masks = masks or {}
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    if teacher is not None:
        teacher.eval()
    x, y = data
    history, best, best_state = [], -1, None
    started = time.perf_counter()
    initial = evaluate(model, val)
    for epoch in range(1, epochs + 1):
        model.train()
        order = torch.randperm(len(y))
        total_loss, correct = 0., 0
        t0 = time.perf_counter()
        epoch_lr = optimizer.param_groups[0]['lr']
        for idx in order.split(batch):
            xb, yb = x[idx], y[idx]
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            if teacher is None:
                loss = F.cross_entropy(logits, yb)
            else:
                with torch.no_grad():
                    teacher_logits = teacher(xb)
                loss = kd_loss(logits, teacher_logits, yb)
            loss.backward()
            for n, p in model.named_parameters():
                if n in masks:
                    p.grad.mul_(masks[n])
            optimizer.step()
            # Also prevents Adam state/weight decay from regrowing masked weights.
            apply_masks(model, masks)
            total_loss += loss.item() * len(idx)
            correct += (logits.argmax(1) == yb).sum().item()
        seconds = time.perf_counter() - t0
        validation = evaluate(model, val)
        history.append(dict(epoch=epoch, lr=epoch_lr, train_loss=total_loss / len(y),
                            train_accuracy=correct / len(y), train_seconds=seconds,
                            val_accuracy=validation['accuracy'], val_loss=validation['loss']))
        if validation['accuracy'] > best:
            best, best_state = validation['accuracy'], copy.deepcopy(model.state_dict())
        pd.DataFrame(history).to_csv(directory / 'history.csv', index=False)
        print(f'{directory.name}: epoch {epoch}/{epochs}, val={best:.4f}, {seconds:.1f}s', flush=True)
        scheduler.step()
    model.load_state_dict(best_state)
    for n, p in model.named_parameters():
        if n in masks:
            assert torch.count_nonzero(p.detach()[masks[n] == 0]) == 0
    elapsed = time.perf_counter() - started
    info = dict(training_seconds=elapsed, best_epoch=int(np.argmax([r['val_accuracy'] for r in history])) + 1,
                initial_val_accuracy=initial['accuracy'], best_val_accuracy=best)
    torch.save(dict(shape=model.shape, state=model.state_dict()), directory / 'model.pt')
    if masks:
        torch.save(masks, directory / 'masks.pt')
    (directory / 'training.json').write_text(json.dumps(info, indent=2))
    return info


def reload_model(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    model = CNN(**ckpt['shape'])
    model.load_state_dict(ckpt['state'])
    return model


def save_storage(model, directory):
    """Compare standalone state dictionaries; sparse format is storage-only."""
    state = {n: p.detach().contiguous() for n, p in model.state_dict().items()}
    torch.save(state, directory / 'dense_state.pt')
    sparse = {}
    for n, p in state.items():
        if p.ndim > 1:
            sparse[n] = {'shape': list(p.shape), 'value': p.reshape(p.shape[0], -1).to_sparse_csr()}
        else:
            sparse[n] = {'shape': list(p.shape), 'value': p}
    torch.save(sparse, directory / 'sparse_state.pt')
    restored = torch.load(directory / 'sparse_state.pt', weights_only=True)
    for n, entry in restored.items():
        value = entry['value']
        if value.layout != torch.strided:
            value = value.to_dense()
        assert torch.equal(state[n], value.reshape(entry['shape'])), n
    return {f'{kind}_bytes': (directory / f'{kind}_state.pt').stat().st_size for kind in ('dense', 'sparse')}


@torch.inference_mode()
def measure_latency(model, threads):
    model.eval()
    records = {}
    for batch in (1, 128):
        x = torch.zeros(batch, 1, 28, 28)
        for _ in range(20):
            model(x)
        timing = Timer('model(x)', globals={'model': model, 'x': x}, num_threads=threads).blocked_autorange(min_run_time=.5)
        records.update({f'latency_b{batch}_ms': timing.median * 1000,
                        f'latency_b{batch}_iqr_ms': timing.iqr * 1000,
                        f'latency_b{batch}_measurements': len(timing.raw_times),
                        f'latency_b{batch}_calls_per_measurement': timing.number_per_run})
    return records


def count_macs(model):
    """Dense MACs and ideal nonzero MACs/sample; excludes bias/ReLU/pool."""
    dense, nonzero = 0, 0
    def hook(layer, inputs, output):
        nonlocal dense, nonzero
        positions = output.shape[-2] * output.shape[-1] if isinstance(layer, nn.Conv2d) else 1
        dense += layer.weight.numel() * positions
        nonzero += torch.count_nonzero(layer.weight).item() * positions
    handles = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.inference_mode():
        model(torch.zeros(1, 1, 28, 28))
    for h in handles:
        h.remove()
    return dict(dense_macs=dense, ideal_nonzero_macs=nonzero, dense_flops=2 * dense)


def collect(model, test, directory, name, method, target, info, threads):
    weights = [p for n, p in model.named_parameters() if n.endswith('weight')]
    total_weights = sum(p.numel() for p in weights)
    nonzero_weights = sum(torch.count_nonzero(p).item() for p in weights)
    row = dict(name=name, method=method, target=target, parameters=sum(p.numel() for p in model.parameters()),
               nonzero_parameters=sum(torch.count_nonzero(p).item() for p in model.parameters()),
               weight_sparsity=1 - nonzero_weights / total_weights,
               test_accuracy=evaluate(model, test)['accuracy'], **info,
               **save_storage(model, directory), **count_macs(model), **measure_latency(model, threads))
    # Explicit scenarios, NOT hardware measurements; inference boundary only.
    for watts in (10, 20, 40):
        row[f'estimated_mj_per_sample_at_{watts}w'] = row['latency_b1_ms'] * watts
    (directory / 'summary.json').write_text(json.dumps(row, indent=2))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=6)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--download', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.threads < 1:
        parser.error('epochs and threads must be positive')
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    seed_all()
    OUT.mkdir(parents=True, exist_ok=True)
    config = dict(seed=SEED, epochs=args.epochs, finetune_epochs=3, threads=args.threads,
                  batch_size=256, training_samples=55000, validation_samples=5000, test_samples=10000,
                  teacher_shape=dict(c1=16, c2=32, hidden=640), student_shape=dict(c1=8, c2=16, hidden=120),
                  lr=.001, finetune_lr=.0002, temperature=4, alpha=.5,
                  kl_direction='student || teacher', sparsities=SPARSITIES, filter_fractions=FILTER_FRACTIONS,
                  device='cpu', normalization='(pixel/255 - 0.5)/0.5')
    config_path = OUT / 'config.json'
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise RuntimeError('Existing results use a different config. Use a separate output directory/check-out.')
    config_path.write_text(json.dumps(config, indent=2))
    environment = dict(python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                       pandas=pd.__version__, platform=platform.platform(), processor=platform.processor(),
                       cpu_count=os.cpu_count(), threads=args.threads, device='cpu',
                       packages={n: importlib.metadata.version(n) for n in ('torch', 'torchvision', 'numpy', 'pandas', 'matplotlib')},
                       cuda_available=torch.cuda.is_available(), mps_available=torch.backends.mps.is_available(),
                       energy_measurement='Unavailable; 10/20/40 W sensitivity estimates only')
    (OUT / 'environment.json').write_text(json.dumps(environment, indent=2))
    train_data, val, test, indices = load_data(args.download)
    np.save(OUT / 'split_indices.npy', indices.numpy())
    rows = []

    def run(name, model, method, target=0., epochs=None, masks=None, teacher=None, extra=None):
        directory = OUT / 'runs' / name
        summary_path = directory / 'summary.json'
        if summary_path.exists():
            row = json.loads(summary_path.read_text())
            model = reload_model(directory / 'model.pt')
            print(f'{name}: loaded completed run', flush=True)
        else:
            if (directory / 'model.pt').exists():
                model = reload_model(directory / 'model.pt')
                info = json.loads((directory / 'training.json').read_text())
            else:
                info = train(model, train_data, val, directory, epochs or args.epochs,
                             .0002 if method in ('global', 'layerwise', 'structured', 'control') else .001,
                             masks=masks, teacher=teacher)
            if extra:
                (directory / 'selection.json').write_text(json.dumps(extra, indent=2))
            row = collect(model, test, directory, name, method, target, info, args.threads)
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT / 'summary.csv', index=False)
        return model

    baseline = run('baseline', CNN(), 'baseline')
    # A single shared 0% pruning control: identical for global and layer-wise masks.
    run('unpruned_finetuned', copy.deepcopy(baseline), 'control', epochs=3)
    for scope in ('global', 'layerwise'):
        for sparsity in SPARSITIES[1:]:
            model = copy.deepcopy(baseline)
            masks = pruning_masks(model, sparsity, scope)
            apply_masks(model, masks)
            run(f'{scope}_{int(sparsity * 100):02d}', model, scope, sparsity, epochs=3, masks=masks)
    for fraction in FILTER_FRACTIONS:
        model, selection = structured_prune(baseline, fraction)
        run(f'structured_{int(fraction * 100):02d}', model, 'structured', fraction, epochs=3, extra=selection)
    seed_all()
    student = CNN(8, 16, 120)
    run('student_plain', copy.deepcopy(student), 'student_plain')
    run('student_distilled', copy.deepcopy(student), 'student_distilled', teacher=baseline)
    print(f'Completed {len(rows)} runs. Results: {OUT}', flush=True)


if __name__ == '__main__':
    main()
