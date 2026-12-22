# Project team: Ahmad Ismail and Omar Beainy
"""The same scoring path serves both the classroom and private replay."""
import json
from . import ROOT
from .entities import ChargingSession
from .features import FEATURES, features
from .models import PortableMLP, RuleBasedModel, MLP


def load_model():
    package = json.loads((ROOT/'checkpoints/demo.json').read_text())
    # Use the selected torch checkpoint when available, or equivalent exported weights.
    path = ROOT/f"checkpoints/seed{package['seed']}.pt"
    if package['engine'] == 'PyTorch' and path.exists():
        try:
            import torch
            if MLP is None:
                raise ImportError
        except ImportError:
            pass
        else:
            obj = torch.load(path, map_location='cpu', weights_only=True)
            model = MLP()
            model.load_state_dict(obj['weights'])

            class Inference:
                def scores(self, X):
                    return model.scores((torch.tensor(X)-obj['mean'])/obj['std']).tolist()
            return Inference(), package
    return PortableMLP(package['weights']), package


def predict(items, model):
    if not isinstance(items, list) or not 1 <= len(items) <= 3:
        raise ValueError('Load one, two or three sessions in a JSON list.')
    return [review(row, model) for row in items]


def review(sample, model):
    session = ChargingSession.parse(sample)
    X = [features(session)]
    score = model.scores(X)[0]
    fail = score >= 0.5
    c, g, p, f, e = X[0]
    clues = []
    if p:
        clues.append(
            f'Power was below 0.1 kW in {p} of the five slots while the status was Charging')
    if f:
        clues.append(
            f'The meter gained less than 1 Wh during {f} charging interval'+('s' if f != 1 else ''))
    if g:
        clues.append(f'The longest gap lasted {g} minute'+('s' if g != 1 else ''))
    if any(r and r[0] == 'Paused' for r in session.readings):
        clues.append('A recorded pause is excluded from low-power and flat-meter checks')
    if not clues:
        clues.append('All five readings arrived and the meter advanced while charging')
    if all(r is None or r[0] == 'Paused' for r in session.readings):
        clues.append('No active charging was observed. Treat this score as inconclusive')
    if p or f:
        action = 'Compare the meter and power logs. Check for a scheduled pause before reporting a fault.'
    elif g:
        action = 'Check the missing messages before drawing conclusions about energy delivery.'
    elif fail:
        action = 'Inspect the remaining session and stop reason before reporting a failure.'
    else:
        action = 'Continue monitoring. Confirm energy delivered and the stop reason at the end.'
    return dict(name=session.name, score=round(score, 5), prediction='Likely failure' if fail else 'Likely success',
                observations=clues, action=action, features=dict(zip(FEATURES, X[0])),
                basic=bool(RuleBasedModel().scores(X)[0]), enhanced=bool(RuleBasedModel(True).scores(X)[0]))
