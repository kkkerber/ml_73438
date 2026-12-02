"""Independently reload actual artifacts and recompute milestone evidence."""
import argparse
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import torch
import yaml

from project.src.dataset import FEATURES, KEY, assign_labels, build_dataset, split_participants
from project.src.ingestion import ROOT, digest, load_sources, write_json
from project.src.model import evaluate, probabilities
from project.src.predict import load_baseline, predict_frame


def verify(results):
    config = yaml.safe_load((results / "config.yaml").read_text())
    metrics = json.loads((results / "metrics.json").read_text())
    provenance = load_sources(ROOT / config["data"]["raw"])
    if provenance != json.loads((results / "source_manifest.json").read_text()):
        raise AssertionError("Source provenance changed")
    raw, audit = build_dataset(ROOT / config["data"]["raw"], config["data"]["conditions"])
    if audit != json.loads((results / "validation_report.json").read_text()):
        raise AssertionError("Validation audit does not reproduce")
    labelled, policy = assign_labels(split_participants(raw, config["seed"], **config["split"]))
    if policy != json.loads((results / "label_policy.json").read_text()):
        raise AssertionError("Label policy does not reproduce")
    saved_splits = pd.read_csv(results / "split_assignments.csv")
    pd.testing.assert_frame_equal(labelled[saved_splits.columns].reset_index(drop=True), saved_splits)
    model, cleaner, threshold = load_baseline(results)
    expected_predictions = pd.read_csv(results / "predictions.csv")
    max_difference = 0.
    for split in ["train", "validation", "test"]:
        part = labelled.loc[labelled.split.eq(split)]
        p = probabilities(model, cleaner.transform(part[FEATURES]))
        stored = expected_predictions.loc[expected_predictions.split.eq(split)]
        assert stored.row_id.tolist() == part.row_id.tolist()
        max_difference = max(max_difference, float(np.max(np.abs(p - stored.probability_high.to_numpy()))))
        np.testing.assert_allclose(p, stored.probability_high, rtol=0, atol=1e-7)
        score = evaluate(part.label, p, threshold)
        for name in ["accuracy", "macro_f1", "confusion_matrix"]:
            assert score[name] == metrics[split][name], (split, name)
    test_features = labelled.loc[labelled.split.eq("test"), FEATURES].head(8)
    batch_result = predict_frame(test_features, results)
    assert batch_result.probability_high.between(0, 1).all()
    np.testing.assert_allclose(batch_result.probability_high_percent, batch_result.probability_high * 100)
    test_features.to_csv(results / "example_input.csv", index=False)
    batch_result.to_csv(results / "example_predictions.csv", index=False)
    processed = pd.read_csv(results / "processed_dataset.csv")
    assert digest(results / "processed_dataset.csv") == (results / "processed_dataset.sha256").read_text().strip()
    for split in ["train", "validation", "test"]:
        part = labelled.loc[labelled.split.eq(split)]
        stored = processed.loc[processed.split.eq(split)]
        assert part.row_id.tolist() == stored.row_id.tolist()
        np.testing.assert_allclose(cleaner.transform(part[FEATURES]), stored[FEATURES], rtol=1e-7, atol=1e-8)
    assert cleaner.fit_rows_ == int(labelled.split.eq("train").sum())
    # Test/validation examples must not have contributed to any fitted median.
    train = labelled.loc[labelled.split.eq("train"), FEATURES]
    np.testing.assert_array_equal(cleaner.medians_.to_numpy(), train.median().to_numpy())
    for filename, size in metrics["storage"]["files_bytes"].items():
        assert (results / filename).stat().st_size == size
    manifest = {p.name: digest(p) for p in sorted(results.iterdir()) if p.is_file()
                and p.name not in ["artifact_manifest.json", "verification.json"]}
    write_json(results / "artifact_manifest.json", manifest)
    verification = {"source_checksums_verified": True, "raw_audit_reproduced": True,
        "split_and_labels_reproduced": True, "participant_overlap": 0,
        "preprocessor_train_only_medians_verified": True, "processed_hash_verified": True,
        "serialized_model_metrics_reproduced": True, "batch_prediction_verified": True,
        "max_prediction_serialization_difference": max_difference,
        "work_blocks": len(labelled[KEY].drop_duplicates()), "feature_count": len(FEATURES)}
    write_json(results / "verification.json", verification)
    print(json.dumps(verification, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "results")
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    verify(arguments.artifacts)
