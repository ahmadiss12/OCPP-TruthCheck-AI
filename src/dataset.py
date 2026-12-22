# Project team: Ahmad Ismail and Omar Beainy
"""Prepare float32 features and padded meter readings."""
import torch
from torch.utils.data import Dataset
from .entities import ChargingSession
from .features import features


class SessionDataset(Dataset):
    def __init__(self, X, y):
        self._X, self._y = X, y

    def __len__(self):
        return len(self._y)

    def __getitem__(self, i):
        return self._X[i], self._y[i]


def tensors(records):
    rows = [ChargingSession.parse(r) for r in records]
    X = torch.tensor([features(s) for s in rows], dtype=torch.float32)
    y = torch.tensor([r['label'] for r in records], dtype=torch.float32)
    # Subtract the register offset before float32 conversion for large meters.
    energy = torch.zeros((len(rows), 5), dtype=torch.float32)
    power = torch.zeros_like(energy)
    mask = torch.zeros_like(energy, dtype=torch.bool)
    charging = torch.zeros_like(mask)
    for i, s in enumerate(rows):
        first = next(a[1] for a in s.readings if a)
        for j, a in enumerate(s.readings):
            if a:
                mask[i, j] = True
                charging[i, j] = a[0] == 'Charging'
                energy[i, j] = a[1]-first
                power[i, j] = a[2]
    delta = energy[:, 1:]-energy[:, :-1]
    active = mask & charging
    X[:, 2] = (active & (power < 0.1)).sum(1)
    X[:, 3] = (active[:, 1:] & active[:, :-1] & (delta < 1)).sum(1)
    return X, y, energy, mask
