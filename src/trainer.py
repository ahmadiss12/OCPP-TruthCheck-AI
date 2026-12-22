# Project team: Ahmad Ismail and Omar Beainy
"""Training is explicit. Importing the dashboard never retrains the model."""
import json
import torch
from torch import nn
from torch.utils.data import DataLoader
from . import ROOT
from .config import load_config
from .dataset import SessionDataset, tensors
from .entities import ChargingSession
from .features import FEATURES, features
from .models import MLP, RuleBasedModel, PortableMLP
from .evaluator import Evaluator


class Trainer:
    def __init__(self, config=None):
        self.config = config or load_config('original')

    def fit(self, seed, X, y, valid, vlabels, mean, std, directory=None):
        torch.manual_seed(seed)
        model = MLP()
        loader = DataLoader(SessionDataset(X, y), batch_size=self.config['batch_size'], shuffle=True)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=(1-y).sum()/y.sum())
        opt = torch.optim.Adam(model.parameters(), lr=self.config['learning_rate'])
        path = (directory or ROOT/'checkpoints') / f'seed{seed}.pt'
        best = (-1, float('-inf'))
        self.history = []
        for epoch in range(1, self.config['epochs'] + 1):
            model.train()
            for xbatch, ybatch in loader:
                opt.zero_grad()
                loss = loss_fn(model(xbatch), ybatch)
                loss.backward()
                opt.step()
            with torch.no_grad():
                f1 = Evaluator.metrics(vlabels, model.scores(valid))['f1']
                rank = (f1, -float(loss_fn(model(valid), vlabels)))
                # End-of-epoch metrics on both full splits at the same weights.
                self.history.append(dict(epoch=epoch, loss=float(loss_fn(model(X),y)),
                    val_loss=-rank[1], accuracy=float(((model.scores(X)>=.5)==y.bool()).float().mean()),
                    val_accuracy=float(((model.scores(valid)>=.5)==vlabels.bool()).float().mean())))
                if rank > best:
                    best = rank
                    torch.save(dict(weights=model.state_dict(), mean=mean, std=std, epoch=epoch,
                                    features=FEATURES, seed=seed), path)
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['weights'])
        return model, best, checkpoint['epoch']


def experiment(config=None, output=None):
    config = config or load_config('original')
    output = output or ROOT/'checkpoints'
    torch.set_num_threads(1)
    rows = json.loads((ROOT/'data/synthetic/experiment.json').read_text())
    splits = [[r for r in rows if r['split'] == s] for s in ('train', 'validation', 'test')]
    groups = [{r['charger'] for r in part} for part in splits]
    assert sum(map(len, groups)) == len(set.union(*groups))
    assert all({r['label'] for r in part} == {0, 1} for part in splits)
    (X, y, _, _), (V, v, _, _), (T, t, _, _) = map(tensors, splits)
    mean, std = X.mean(0), X.std(0).clamp_min(1e-6)
    def norm(x): return (x-mean)/std
    evaluator = Evaluator()
    results = []
    for name, enabled in [('Basic rules', False), ('Enhanced rules', True)]:
        results.append(dict(method=name, seed=None, features=FEATURES[:4 if enabled else 2],
                            **evaluator.evaluate(RuleBasedModel(enabled), T.tolist(), t, splits[2])))
    candidates = []
    for seed in config['seeds']:
        model, rank, epoch = Trainer(config).fit(seed, norm(X), y, norm(V), v, mean, std, output)
        candidates.append((rank, seed, model))
        results.append(dict(method='MLP', seed=seed, features=FEATURES, epoch=epoch, val_f1=rank[0],
                            **evaluator.evaluate(model, norm(T), t, splits[2])))
    _, seed, chosen = max(candidates, key=lambda entry: entry[0])
    weights = chosen.export(mean, std)
    portable = PortableMLP(weights)
    for part in splits:
        raw = [features(ChargingSession.parse(r)) for r in part]
        assert torch.allclose(torch.tensor(portable.scores(raw)),
                              chosen.scores(norm(tensors(part)[0])), atol=1e-5)
    package = dict(weights=weights, seed=seed, engine='PyTorch', results=results)
    (output/'demo.json').write_text(json.dumps(package, indent=2))
    print('Selected by validation:', seed)
    for r in results:
        print(r['method'], r['seed'], round(r['f1'], 4), r['false_alarms'])
