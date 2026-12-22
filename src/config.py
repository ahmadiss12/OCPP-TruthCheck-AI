"""Experiment settings for Ahmad Ismail and Omar Beainy."""
import json
import math
from pathlib import Path
from . import ROOT


def load_config(name, path=None):
    path = Path(path) if path else ROOT / 'configs' / (name + '.json')
    data = json.loads(path.read_text(encoding='utf-8'))
    if name is None and isinstance(data, dict):
        name = data.get('experiment')
    keys = {'experiment', 'epochs', 'batch_size', 'learning_rate', 'seeds'}
    if not isinstance(data, dict) or set(data) != keys:
        raise ValueError('Expected exactly these settings: ' + ', '.join(sorted(keys)))
    if data['experiment'] != name or name not in ('original', 'sliding', 'mixed'):
        raise ValueError('Wrong experiment for ' + str(path))
    for key in ('epochs', 'batch_size'):
        if type(data[key]) is not int or data[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    rate = data['learning_rate']
    if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
        raise ValueError('learning_rate must be a positive finite number')
    seeds = data['seeds']
    if (not isinstance(seeds, list) or not seeds or
            any(type(s) is not int or not 0 <= s < 2**32 for s in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError('Use distinct integer seeds between 0 and 4294967295')
    return data
