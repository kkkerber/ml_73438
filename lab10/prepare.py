"""Build the fixed fixture from local Fashion-MNIST, without network downloads."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / 'lab10'


def main():
    run = ROOT / 'lab07/results/runs/layerwise_25'
    summary = json.loads((run / 'summary.json').read_text())
    artifact = run / 'model.pt'
    manifest = dict(
        artifact=artifact.relative_to(ROOT).as_posix(),
        sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
        selection='Highest saved Lab 7 validation accuracy; no test-set model selection',
        validation_accuracy=0.9082, lab07_test_accuracy=summary['test_accuracy'],
        regression_threshold=summary['test_accuracy'] - 0.02,
        threshold_status='PROVISIONAL: Lab 8 unavailable; replace with Lab 8 accuracy minus 0.02',
        normalization='(pixel/255 - 0.5)/0.5', input_range=[-1, 1], input_shape=[28, 28],
        input_dtype='float32', output='10 softmax probabilities in Fashion-MNIST label order',
        classes=['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot'])
    (LAB / 'model_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    raw = ROOT / 'data/FashionMNIST/raw'
    images = np.frombuffer((raw / 't10k-images-idx3-ubyte').read_bytes(), dtype=np.uint8, offset=16).reshape(10000, 28, 28)
    labels = np.frombuffer((raw / 't10k-labels-idx1-ubyte').read_bytes(), dtype=np.uint8, offset=8)
    indices = np.random.default_rng(73438).permutation(10000)[:1000]
    path = LAB / 'fixtures/regression_1000.npz'
    np.savez_compressed(path, images=images[indices], labels=labels[indices], indices=indices)
    metadata = dict(dataset='Fashion-MNIST official test split', seed=73438, samples=1000,
                    sampling='default_rng(seed).permutation(10000)[:1000], fixed before regression evaluation',
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (LAB / 'fixtures/manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    # Representative normalized request; load test uses a rotating pool from the same fixture.
    image = (images[indices[0]].astype(np.float32) / 255 - .5) / .5
    (LAB / 'fixtures/request.json').write_text(json.dumps({'image': image.tolist()}) + '\n')


if __name__ == '__main__':
    main()
