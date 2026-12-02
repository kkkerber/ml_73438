"""One fixed lightweight FP32 MLP, selected using validation participants only."""
import copy
import random
from time import perf_counter_ns

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, brier_score_loss, classification_report,
                             confusion_matrix, f1_score, log_loss, roc_auc_score)
from torch import nn

CLASS_NAMES = ["Low", "High"]


class WorkloadMLP(nn.Sequential):
    def __init__(self, input_size, hidden_sizes=(32, 16)):
        super().__init__(nn.Linear(input_size, hidden_sizes[0]), nn.ReLU(),
                         nn.Linear(hidden_sizes[0], hidden_sizes[1]), nn.ReLU(),
                         nn.Linear(hidden_sizes[1], 2))


def seed_all(seed, threads):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def probabilities(model, X):
    model.eval()
    with torch.inference_mode():
        return model(torch.as_tensor(X, dtype=torch.float32)).softmax(dim=1)[:, 1].numpy()


def evaluate(y, probability, threshold=.5):
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    if len(y) != len(probability) or not np.isfinite(probability).all() or not ((probability >= 0) & (probability <= 1)).all():
        raise ValueError("Invalid probability vector")
    predicted = (probability >= threshold).astype(int)
    return {"rows": len(y), "accuracy": float(accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=[0, 1], average="macro", zero_division=0)),
            "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
            "confusion_matrix_order": CLASS_NAMES,
            "classification_report": classification_report(y, predicted, labels=[0, 1],
                target_names=CLASS_NAMES, output_dict=True, zero_division=0),
            "roc_auc": float(roc_auc_score(y, probability)) if len(np.unique(y)) == 2 else None,
            "brier_score": float(brier_score_loss(y, probability)),
            "log_loss": float(log_loss(y, np.column_stack([1 - probability, probability]), labels=[0, 1]))}


def train(X_train, y_train, X_val, y_val, settings, seed):
    seed_all(seed, settings["threads"])
    model = WorkloadMLP(X_train.shape[1], settings["hidden_sizes"])
    optimizer = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"],
                                 weight_decay=settings["weight_decay"])
    criterion = nn.CrossEntropyLoss()
    X = torch.as_tensor(X_train, dtype=torch.float32)
    y = torch.as_tensor(np.asarray(y_train), dtype=torch.long)
    generator = torch.Generator().manual_seed(seed)
    best_key, best_state, best_epoch, stale = None, None, 0, 0
    history = []
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        order = torch.randperm(len(X), generator=generator)
        total_loss = 0.
        for indices in order.split(settings["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(X[indices]), y[indices])
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        p = probabilities(model, X_val)
        val = evaluate(y_val, p, settings["decision_threshold"])
        history.append({"epoch": epoch, "train_loss": total_loss / len(X),
                        "validation_loss": val["log_loss"], "validation_macro_f1": val["macro_f1"],
                        "validation_accuracy": val["accuracy"]})
        key = (val["macro_f1"], -val["log_loss"])
        if best_key is None or key > best_key:
            best_key, best_state, best_epoch, stale = key, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}: train loss={history[-1]['train_loss']:.4f}; "
                  f"validation macro-F1={val['macro_f1']:.4f}", flush=True)
        if stale >= settings["patience"]:
            break
    model.load_state_dict(best_state)
    model.eval()
    return model, history, best_epoch


def benchmark(model, preprocessor, frame, warmup=100, requests=1000):
    if requests < 1 or warmup < 0 or len(frame) == 0:
        raise ValueError("Invalid benchmark settings")
    # DataFrame selection and disk I/O are excluded from both timing scopes.
    rows = [frame.iloc[[i]].copy() for i in range(len(frame))]
    tensors = [torch.from_numpy(preprocessor.transform(row)) for row in rows]
    samples = []
    model.eval()
    with torch.inference_mode():
        for i in range(warmup):
            model(tensors[i % len(rows)]).softmax(dim=1)
            model(torch.from_numpy(preprocessor.transform(rows[i % len(rows)]))).softmax(dim=1)
        for i in range(requests):
            idx = i % len(rows)
            start = perf_counter_ns()
            model(tensors[idx]).softmax(dim=1)
            forward_ms = (perf_counter_ns() - start) / 1e6
            start = perf_counter_ns()
            model(torch.from_numpy(preprocessor.transform(rows[idx]))).softmax(dim=1)
            total_ms = (perf_counter_ns() - start) / 1e6
            samples.append({"request": i, "forward_ms": forward_ms, "preprocessing_and_forward_ms": total_ms})
    table = pd.DataFrame(samples)
    summary = {"device": "cpu", "batch_size": 1, "threads": torch.get_num_threads(),
               "warmup_requests_per_scope": warmup, "measured_requests_per_scope": requests,
               "excluded": "disk I/O, CSV parsing, schema validation and DataFrame row selection"}
    for name in ["forward_ms", "preprocessing_and_forward_ms"]:
        summary[name] = {"median": float(table[name].median()), "p95": float(table[name].quantile(.95))}
    return summary, table
