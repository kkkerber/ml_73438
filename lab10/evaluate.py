"""Evaluate the fixed 1000 images through the real HTTP handler."""
import hashlib
import json
from pathlib import Path
import platform
import time

import numpy as np
import torch
from fastapi.testclient import TestClient

from lab10.app import create_app
from lab10.model import MANIFEST

LAB = Path(__file__).resolve().parent


def load_fixture():
    path = LAB / 'fixtures/regression_1000.npz'
    metadata = json.loads((LAB / 'fixtures/manifest.json').read_text())
    if hashlib.sha256(path.read_bytes()).hexdigest() != metadata['sha256']:
        raise ValueError('Regression fixture checksum mismatch')
    with np.load(path, allow_pickle=False) as data:
        images, labels = data['images'], data['labels']
    assert images.shape == (1000, 28, 28) and labels.shape == (1000,)
    return (images.astype(np.float32) / 255 - .5) / .5, labels


def evaluate_api():
    images, labels = load_fixture()
    correct = 0
    started = time.perf_counter()
    with TestClient(create_app()) as client:
        for image, label in zip(images, labels):
            response = client.post('/predict', json={'image': image.tolist()})
            response.raise_for_status()
            result = response.json()
            probabilities = np.asarray(result['probabilities'])
            assert probabilities.shape == (10,) and np.isfinite(probabilities).all()
            assert (probabilities >= 0).all() and (probabilities <= 1).all()
            assert abs(probabilities.sum() - 1) < 1e-5
            assert result['prediction'] == int(probabilities.argmax())
            correct += result['prediction'] == int(label)
    manifest = json.loads(MANIFEST.read_text())
    return dict(samples=1000, correct=correct, accuracy=correct / 1000,
                threshold=manifest['regression_threshold'], threshold_status=manifest['threshold_status'],
                passed=correct / 1000 >= manifest['regression_threshold'],
                seconds=time.perf_counter() - started, python=platform.python_version(),
                torch=torch.__version__, platform=platform.platform())


if __name__ == '__main__':
    result = evaluate_api()
    (LAB / 'results').mkdir(exist_ok=True)
    (LAB / 'results/regression.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 1)
