"""Small serving-only implementation of the Lab 7 CNN (no training imports)."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = Path(__file__).with_name('model_manifest.json')


class CNN(nn.Module):
    def __init__(self, c1=16, c2=32, hidden=640):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c1, 3, padding=1)
        self.conv2 = nn.Conv2d(c1, c2, 3, padding=1)
        self.fc1 = nn.Linear(c2 * 7 * 7, hidden)
        self.fc2 = nn.Linear(hidden, 10)

    def forward(self, x):
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def load_model():
    manifest = json.loads(MANIFEST.read_text())
    artifact = ROOT / manifest['artifact']
    if hashlib.sha256(artifact.read_bytes()).hexdigest() != manifest['sha256']:
        raise ValueError('Model artifact checksum mismatch')
    checkpoint = torch.load(artifact, map_location='cpu', weights_only=True)
    model = CNN(**checkpoint['shape'])
    model.load_state_dict(checkpoint['state'], strict=True)
    return model.eval()
