"""The fixed five-feature contract used for both training and inference."""
from abc import ABC, abstractmethod

FEATURES = ['changes', 'gap', 'low_power', 'flat_meter', 'gain_kwh']


class Feature(ABC):
    @abstractmethod
    def values(self, rows): ...


class Status(Feature):
    def values(self, rows):
        return [sum(1 for a, b in zip(rows, rows[1:]) if a and b and a[0] != b[0])]


class Communication(Feature):
    def values(self, rows):
        gap = longest = 0
        for a in rows:
            gap = gap+1 if a is None else 0
            longest = max(longest, gap)
        return [longest]


class EnergyConsistency(Feature):
    def values(self, rows):
        observed = [a for a in rows if a]
        low = sum(a[0] == 'Charging' and a[2] < 0.1 for a in observed)
        flat = sum(1 for a, b in zip(
            rows, rows[1:]) if a and b and a[0] == b[0] == 'Charging' and b[1]-a[1] < 1)
        return [low, flat, (observed[-1][1]-observed[0][1])/1000]


def features(session):
    return [x for group in (Status(), Communication(), EnergyConsistency()) for x in group.values(session.readings)]
