# Project team: Ahmad Ismail and Omar Beainy
"""Shared interface, fixed rules, portable inference and optional PyTorch MLP."""
from abc import ABC, abstractmethod
from math import exp


class Model(ABC):
    @abstractmethod
    def scores(self, X): ...


class RuleBasedModel(Model):
    def __init__(self, enhanced=False):
        self._enhanced = enhanced

    def scores(self, X):
        return [int(c >= 3)+int(g >= 2)+(int(p >= 2)+int(f >= 2) if self._enhanced else 0)
                for c, g, p, f, e in X]


class PortableMLP(Model):
    """Same two linear layers as the trainer, using only standard Python."""

    def __init__(self, weights):
        self._w = weights

    def scores(self, X):
        w = self._w
        result = []
        for x in X:
            z = [(v-m)/s for v, m, s in zip(x, w['mean'], w['std'])]
            hidden = [max(0, b+sum(k*v for k, v in zip(row, z))) for row, b in zip(w['W'], w['b'])]
            logit = w['d']+sum(k*v for k, v in zip(w['V'], hidden))
            result.append(1/(1+exp(-max(-60, min(60, logit)))))
        return result


# Keep the lightweight app usable on a computer without PyTorch.
try:
    import torch
    from torch import nn
except ImportError:
    MLP = None
else:
    class MLP(nn.Module, Model):
        def __init__(self):
            super().__init__()
            self._layers = nn.Sequential(nn.Linear(5, 8), nn.ReLU(), nn.Linear(8, 1))

        def forward(self, x):
            return self._layers(x).squeeze(-1)

        @torch.no_grad()
        def scores(self, X):
            self.eval()
            return self(X).sigmoid()

        def export(self, mean, std):
            a, _, b = self._layers
            return dict(mean=mean.tolist(), std=std.tolist(), W=a.weight.tolist(),
                        b=a.bias.tolist(), V=b.weight[0].tolist(), d=b.bias.item())
