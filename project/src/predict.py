"""Batch prediction from a canonical numeric feature CSV; no manual SMS input."""
import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
import torch

from project.src.dataset import FEATURES, PHYSIOLOGY
from project.src.ingestion import ROOT
from project.src.model import CLASS_NAMES, WorkloadMLP, probabilities


def load_baseline(artifacts):
    artifacts = Path(artifacts)
    checkpoint = torch.load(artifacts / "baseline_fp32.pt", map_location="cpu", weights_only=True)
    if checkpoint["features"] != FEATURES or checkpoint["class_names"] != CLASS_NAMES:
        raise ValueError("Checkpoint schema does not match this inference implementation")
    model = WorkloadMLP(checkpoint["input_size"], checkpoint["hidden_sizes"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    cleaner = joblib.load(artifacts / "preprocessor.joblib")
    return model, cleaner, checkpoint["decision_threshold"]


def predict_frame(frame, artifacts):
    if not set(FEATURES).issubset(frame):
        raise ValueError(f"Missing canonical input columns: {set(FEATURES) - set(frame)}")
    numeric = frame[FEATURES].apply(pd.to_numeric, errors="raise")
    if numeric[PHYSIOLOGY].eq(999).any().any() or numeric.eq(999).all(axis=1).any():
        raise ValueError("Raw missing markers must be converted to NaN before inference")
    if numeric.isna().all(axis=1).any():
        raise ValueError("A minute with all modalities missing cannot support a prediction")
    model, cleaner, threshold = load_baseline(artifacts)
    probability = probabilities(model, cleaner.transform(numeric))
    result = frame.copy()
    result["probability_high"] = probability
    result["probability_high_percent"] = probability * 100
    result["prediction"] = np.where(probability >= threshold, "High", "Low")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    frame = pd.read_csv(args.input)
    if frame.empty:
        raise ValueError("Input CSV is empty")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Use a separate output file to preserve input data")
    result = predict_frame(frame, args.artifacts)
    result.to_csv(args.output, index=False)
    print(f"Saved {len(result)} predictions to {args.output}. Percentages are uncalibrated P(High).")


if __name__ == "__main__":
    main()
