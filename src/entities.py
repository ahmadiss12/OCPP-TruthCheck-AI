"""Objects for a single raw message or a five-minute sample."""
from dataclasses import dataclass
from datetime import datetime
from math import isfinite


@dataclass
class OcppMessage:
    time: datetime
    event: str
    payload: dict


@dataclass
class ChargingSession:
    name: str
    readings: list

    @classmethod
    def parse(cls, obj):
        if not isinstance(obj, dict) or not isinstance(obj.get('name'), str) or not 1 <= len(obj['name'].strip()) <= 60:
            raise ValueError('Give each sample a name of 1–60 characters.')
        rows = obj.get('readings')
        if not isinstance(rows, list) or len(rows) != 5:
            raise ValueError('Each sample needs exactly five one-minute slots.')
        last = None
        for i, a in enumerate(rows, 1):
            if a is None:
                continue
            if not isinstance(a, list) or len(a) != 3 or a[0] not in ('Charging', 'Paused'):
                raise ValueError(
                    f'Minute {i}: use Charging, Paused, or null for a missing reading.')
            if not all(type(v) in (int, float) and 0 <= v <= 1e10 and isfinite(v) for v in a[1:]):
                raise ValueError(f'Minute {i}: enter nonnegative meter Wh and power kW.')
            if last is not None and a[1] < last:
                raise ValueError(f'Minute {i}: cumulative energy cannot decrease.')
            last = a[1]
        if sum(a is not None for a in rows) < 2:
            raise ValueError('At least two meter readings are needed.')
        return cls(obj['name'].strip(), rows)
