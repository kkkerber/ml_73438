"""Inputs are already normalized: (uint8_pixel / 255 - 0.5) / 0.5."""
import numpy as np
import torch


def preprocess(image):
    array = np.asarray(image)
    if array.shape != (28, 28):
        raise ValueError('image must have shape [28, 28]')
    if array.dtype.kind not in 'fiu':
        raise ValueError('image must contain numbers, excluding booleans')
    if not np.isfinite(array).all() or (array < -1).any() or (array > 1).any():
        raise ValueError('image values must be finite and in [-1, 1]')
    return torch.from_numpy(np.array(array, dtype=np.float32, copy=True)).reshape(1, 1, 28, 28)
