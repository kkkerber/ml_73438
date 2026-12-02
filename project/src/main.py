"""Download (optional), audit, split, train and evaluate the SWELL-KW baseline."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
import torch
import yaml

from project.src.dataset import FEATURES, KEY, assign_labels, build_dataset, split_participants
from project.src.ingestion import ROOT, digest, load_sources, write_json
from project.src.model import CLASS_NAMES, benchmark, evaluate, probabilities, train
from project.src.preprocessing import Preprocessor


def plot_results(results, history, metrics):
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/workload-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    h = pd.DataFrame(history)
    axes[0].plot(h.epoch, h.train_loss, label="Training loss")
    axes[0].plot(h.epoch, h.validation_loss, label="Validation loss")
    axes[0].axvline(metrics["model"]["selected_epoch"], color="gray", linestyle="--", label="Selected epoch")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="FP32 baseline training")
    axes[0].legend()
    ConfusionMatrixDisplay(np.asarray(metrics["test"]["confusion_matrix"]), display_labels=CLASS_NAMES).plot(
        ax=axes[1], colorbar=False, cmap="Blues")
    axes[1].set_title("Held-out participants: minute-level predictions")
    fig.tight_layout()
    fig.savefig(results / "baseline_results.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download missing pinned official files")
    parser.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if config["label"] != {"source": "MentalEffort", "rule": "training_block_median", "ties": "high"}:
        raise ValueError("Unsupported label policy; implement and audit a changed policy explicitly")
    results = args.output.resolve()
    results.mkdir(parents=True, exist_ok=True)
    raw_dir = ROOT / config["data"]["raw"]
    source = load_sources(raw_dir, args.download)
    write_json(results / "source_manifest.json", source)
    print("Official source checksums verified.", flush=True)
    raw, validation = build_dataset(raw_dir, config["data"]["conditions"])
    write_json(results / "validation_report.json", validation)
    if validation["participants"] != config["data"]["expected_participants"]:
        raise ValueError("Unexpected participant count")
    snapshot = raw.copy(deep=True)
    data = split_participants(raw, config["seed"], **config["split"])
    data, label_report = assign_labels(data)
    write_json(results / "label_policy.json", label_report)
    splits = {name: data.loc[data.split.eq(name)].copy() for name in ["train", "validation", "test"]}
    split_report = {}
    for name, part in splits.items():
        split_report[name] = {"participants": sorted(part.participant_id.unique().tolist()),
                              "rows": len(part), "blocks": len(part[KEY].drop_duplicates()),
                              "class_counts": {CLASS_NAMES[int(k)]: int(v) for k, v in part.label.value_counts().items()}}
    write_json(results / "split_report.json", split_report)
    data[["row_id", *KEY, "timestamp", "split", "label"]].to_csv(results / "split_assignments.csv", index=False)
    data[[*KEY, "split", "MentalEffort", "nasa_tlx_unweighted", "label"]].drop_duplicates(KEY).to_csv(
        results / "block_labels.csv", index=False)

    cleaner = Preprocessor(**config["preprocessing"])
    X = {"train": cleaner.fit_transform(splits["train"][FEATURES])}
    X.update({name: cleaner.transform(splits[name][FEATURES]) for name in ["validation", "test"]})
    joblib.dump(cleaner, results / "preprocessor.joblib")
    write_json(results / "fitted_preprocessor.json", cleaner.summary())
    write_json(results / "feature_schema.json", {"features": FEATURES, "class_names": CLASS_NAMES,
        "units": "Source feature units retained; do not assume clinical units for SCL or mouse distance",
        "missing_values": "CSV NaN/empty allowed; raw-source sentinels must first be canonicalized by ingestion"})
    transformed = pd.concat([pd.DataFrame(X[name], columns=FEATURES).assign(
        row_id=splits[name].row_id.to_numpy(), split=name, label=splits[name].label.to_numpy())
        for name in splits], ignore_index=True)
    transformed.to_csv(results / "processed_dataset.csv", index=False, float_format="%.9g")
    (results / "processed_dataset.sha256").write_text(digest(results / "processed_dataset.csv") + "\n")
    print(f"Dataset: {len(data)} work minutes, {validation['participants']} participants, "
          f"{len(FEATURES)} inputs; RSME threshold={label_report['threshold_source_units']}", flush=True)
    for name, info in split_report.items():
        print(f"{name}: {len(info['participants'])} participants, {info['rows']} minutes, {info['class_counts']}", flush=True)
    model, history, selected = train(X["train"], splits["train"].label,
                                    X["validation"], splits["validation"].label,
                                    config["training"], config["seed"])
    pd.DataFrame(history).to_csv(results / "training_history.csv", index=False)
    checkpoint = {"state_dict": model.state_dict(), "input_size": len(FEATURES),
                  "hidden_sizes": config["training"]["hidden_sizes"], "features": FEATURES,
                  "class_names": CLASS_NAMES, "decision_threshold": config["training"]["decision_threshold"],
                  "selected_epoch": selected, "seed": config["seed"], "label_policy": label_report}
    torch.save(checkpoint, results / "baseline_fp32.pt")
    threshold = config["training"]["decision_threshold"]
    metrics = {"project": "Lightweight Multimodal Cognitive Workload Estimation Using Neural Networks",
               "milestone": "data pipeline and trained FP32 neural baseline",
               "dataset": {"name": "SWELL-KW", "doi": source["doi"], "version": source["version"],
                           "rows": len(data), "participants": validation["participants"],
                           "features": len(FEATURES), "work_blocks": validation["blocks"]},
               "seed": config["seed"], "split": split_report,
               "label": label_report,
               "model": {"type": "MLP", "architecture": [len(FEATURES), *config["training"]["hidden_sizes"], 2],
                         "precision": "FP32", "parameters": sum(p.numel() for p in model.parameters()),
                         "selected_epoch": selected, "epochs_executed": len(history),
                         "selection": "highest validation macro-F1, lower validation log-loss breaks ties",
                         "decision_threshold": threshold,
                         "probabilities": "softmax estimates, uncalibrated; not percent brain utilization"},
               "quantization": {"status": "not performed at this baseline milestone", "f1_decrease": None}}
    prediction_tables = []
    train_prevalence = float(splits["train"].label.mean())
    # A constant training prevalence gives the same majority classification but
    # meaningful probability metrics (rather than a hard confidence of 0 or 1).
    dummy_probability = train_prevalence
    dummy_metrics = {}
    for name, part in splits.items():
        p = probabilities(model, X[name])
        metrics[name] = evaluate(part.label, p, threshold)
        dummy_metrics[name] = evaluate(part.label, np.full(len(part), dummy_probability), threshold)
        pred = part[["row_id", *KEY, "timestamp", "split", "label"]].copy()
        pred["probability_high"] = p
        pred["probability_high_percent"] = p * 100
        pred["prediction"] = (p >= threshold).astype(int)
        prediction_tables.append(pred)
    predictions = pd.concat(prediction_tables, ignore_index=True)
    predictions.to_csv(results / "predictions.csv", index=False)
    metrics["majority_reference"] = {"fit": "training majority class only", "metrics": dummy_metrics}
    test_predictions = predictions.loc[predictions.split.eq("test")]
    per_subject = []
    for participant, part in test_predictions.groupby("participant_id", sort=True):
        score = evaluate(part.label, part.probability_high, threshold)
        per_subject.append({"participant_id": participant, "rows": len(part),
                            "accuracy": score["accuracy"], "macro_f1": score["macro_f1"],
                            "observed_classes": int(part.label.nunique())})
    pd.DataFrame(per_subject).to_csv(results / "test_participant_metrics.csv", index=False)
    metrics["test"]["participant_mean_macro_f1"] = float(np.mean([p["macro_f1"] for p in per_subject]))
    block_predictions = predictions.groupby([*KEY, "split"], as_index=False).agg(
        label=("label", "first"), probability_high=("probability_high", "mean"), minutes=("row_id", "size"))
    block_predictions.to_csv(results / "block_predictions.csv", index=False)
    blocks_test = block_predictions.loc[block_predictions.split.eq("test")]
    metrics["test_block_aggregated"] = evaluate(blocks_test.label, blocks_test.probability_high, threshold)
    timing, timing_samples = benchmark(model, cleaner, splits["test"][FEATURES], **config["benchmark"])
    metrics["cpu_latency"] = timing
    timing_samples.to_csv(results / "latency_samples.csv", index=False)
    sizes = {name: (results / name).stat().st_size for name in
             ["baseline_fp32.pt", "preprocessor.joblib", "feature_schema.json", "label_policy.json"]}
    metrics["storage"] = {"files_bytes": sizes, "deployable_total_bytes": sum(sizes.values()),
                           "raw_fp32_parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
                           "runtime_included": False}
    metrics["targets"] = {"preliminary_macro_f1": config["targets"]["macro_f1"],
        "macro_f1_met": metrics["test"]["macro_f1"] >= config["targets"]["macro_f1"],
        "latency_ms": config["targets"]["latency_ms"],
        "latency_met": timing["preprocessing_and_forward_ms"]["p95"] <= config["targets"]["latency_ms"],
        "artifact_bytes": config["targets"]["artifact_bytes"],
        "artifact_size_met": sum(sizes.values()) <= config["targets"]["artifact_bytes"]}
    metrics["limitations"] = ["25 participants, one fixed 15/5/5 participant split and one model seed",
        "75 block-level self-reports propagated to correlated minutes; minutes are not independent labels",
        "Low/High are relative to the training-block RSME median, not a medical threshold",
        "Substantial physiological missingness is imputed using training medians",
        "Softmax percentages are uncalibrated probability estimates",
        "No INT8 comparison or real-time sensor integration at this milestone"]
    write_json(results / "metrics.json", metrics)
    (results / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    packages = ["numpy", "pandas", "scikit-learn", "scipy", "torch", "PyYAML", "joblib", "matplotlib"]
    hardware = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        info = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        if info.returncode == 0:
            hardware = info.stdout.strip()
    write_json(results / "environment.json", {"python": platform.python_version(), "platform": platform.platform(),
        "cpu": hardware, "device": "cpu", "threads": torch.get_num_threads(),
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "source_code_sha256": {p.name: digest(p) for p in sorted((ROOT / "src").glob("*.py"))}})
    pd.testing.assert_frame_equal(raw, snapshot)
    # Verify the original bytes were never rewritten by cleaning, training or reporting.
    load_sources(raw_dir)
    plot_results(results, history, metrics)
    print(f"Selected epoch {selected}; test accuracy={metrics['test']['accuracy']:.4f}; "
          f"test macro-F1={metrics['test']['macro_f1']:.4f}; "
          f"full-path p95={timing['preprocessing_and_forward_ms']['p95']:.3f} ms", flush=True)
    print(f"Milestone artifacts: {results}", flush=True)


if __name__ == "__main__":
    main()
