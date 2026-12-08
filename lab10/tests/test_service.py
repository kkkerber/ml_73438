import json
from unittest.mock import patch

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from lab10.app import create_app
from lab10.evaluate import LAB, evaluate_api, load_fixture
from lab10.model import load_model
from lab10.preprocessing import preprocess


@pytest.fixture(scope='module')
def client():
    with TestClient(create_app()) as client:
        yield client


def test_preprocess_preserves_training_scale():
    image = np.zeros((28, 28), dtype=np.float64)
    image[0, :3] = [-1, 0, 1]
    actual = preprocess(image)
    assert actual.shape == (1, 1, 28, 28)
    assert actual.dtype == torch.float32 and actual.device.type == 'cpu'
    assert actual[0, 0, 0, :3].tolist() == [-1, 0, 1]
    assert image.dtype == np.float64  # caller's array is not mutated


@pytest.mark.parametrize('image', [np.zeros((784,)), np.zeros((28, 27)),
    np.full((28, 28), np.nan), np.full((28, 28), np.inf),
    np.full((28, 28), -1.01), np.full((28, 28), 1.01),
    np.zeros((28, 28), dtype=bool), np.full((28, 28), '0')])
def test_preprocess_rejects_bad_images(image):
    with pytest.raises(ValueError):
        preprocess(image)


def test_health(client):
    assert client.get('/health').json()['status'] == 'ok'


def test_load_once_per_lifespan():
    real_loader = load_model
    with patch('lab10.app.load_model', wraps=real_loader) as loader:
        with TestClient(create_app()) as client:
            for _ in range(3):
                assert client.post('/predict', json={'image': [[0.] * 28 for _ in range(28)]}).status_code == 200
                assert client.get('/health').status_code == 200
            assert loader.call_count == 1


@pytest.mark.parametrize('payload', [{}, {'image': []}, {'image': [[0.] * 27] * 28},
    {'image': [[[0.] * 28] * 28]}, {'image': [[2.] * 28] * 28},
    {'image': [[True] * 28] * 28}, {'image': [['0'] * 28] * 28},
    {'image': None}, {'image': [[0.] * 28] * 28, 'unexpected': 1}])
def test_api_bad_input_returns_400(client, payload):
    response = client.post('/predict', json=payload)
    assert response.status_code == 400
    assert response.json()['detail']


@pytest.mark.parametrize('body', ['{', '{"image":NaN}', '{"image":Infinity}', 'null'])
def test_api_invalid_json_values(client, body):
    response = client.post('/predict', content=body, headers={'content-type': 'application/json'})
    assert response.status_code == 400
    assert response.json()['detail']


def test_api_nonfinite_pixel_returns_clear_400(client):
    body = json.dumps({'image': [[float('nan')] * 28] * 28})
    response = client.post('/predict', content=body, headers={'content-type': 'application/json'})
    assert response.status_code == 400
    assert 'finite' in response.text or 'less_than_equal' in response.text


def test_api_matches_original_lab07_checkpoint(client):
    from lab07.src.compression import reload_model
    original = reload_model(LAB.parent / 'lab07/results/runs/layerwise_25/model.pt').eval()
    images, _ = load_fixture()
    with torch.inference_mode():
        expected = original(torch.from_numpy(images[:10, None])).softmax(1).numpy()
    for image, probabilities in zip(images[:10], expected):
        response = client.post('/predict', json={'image': image.tolist()})
        assert response.status_code == 200
        result = response.json()
        np.testing.assert_allclose(result['probabilities'], probabilities, rtol=2e-5, atol=1e-7)
        assert result['confidence'] == max(result['probabilities'])


def test_regression_1000_images():
    result = evaluate_api()
    assert result['passed'], f"accuracy={result['accuracy']:.4f} < threshold={result['threshold']:.4f}"


def test_missing_or_changed_artifact_stops_startup(tmp_path):
    import lab10.model as module
    bad_manifest = json.loads(module.MANIFEST.read_text())
    bad_manifest['sha256'] = '0' * 64
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(bad_manifest))
    with patch.object(module, 'MANIFEST', path), pytest.raises(ValueError, match='checksum'):
        with TestClient(create_app()):
            pass
