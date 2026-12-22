# Project team: Ahmad Ismail and Omar Beainy
"""Run with python -m src.compare. Does not change the original checkpoint."""
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import torch
from . import ROOT
from .config import load_config
from .dataset import tensors
from .trainer import Trainer
from .models import PortableMLP, RuleBasedModel
from .simulator import SessionSimulator, group
from .labeling import SessionLabeler
from .prediction import review


def rolling_examples():
    sessions = json.loads((ROOT/'data/processed/sessions.json').read_text())
    rng = random.Random(56)
    kinds = ['freeze', 'lost', 'combined', 'mismatch', 'late fault',
             'recovery', 'pause', 'brief loss', 'recovered freeze']
    for i, s in enumerate(sessions):
        if s['net_wh'] <= 0:
            continue
        # Require five subsequent minutes before assigning a no-stop example.
        for m in range(5, len(s['minutes'])+1):
            rows = s['minutes'][m-5:m]
            if not all(rows) or s['seconds'] <= (m+5)*60:
                continue
            base = dict(name=f'public-{i}-{m}', split=group(s['charger']),
                        charger=s['charger'], readings=rows, label=0)
            yield base
            # One alternative history per window. Only the synthetic branch can fail.
            kind = rng.choice(kinds)
            scenario = 'freeze' if kind == 'recovered freeze' else kind
            yield dict(base, readings=SessionSimulator.simulate(rows, scenario),
                       label=SessionLabeler.simulated(kind), kind=kind)


def fit(rows, config=None):
    config = config or load_config('sliding')
    start = perf_counter()
    train, valid = [[r for r in rows if r['split']==part] for part in ('train','validation')]
    X,y,*_ = tensors(train)
    V,v,*_ = tensors(valid)
    mean, std = X.mean(0), X.std(0).clamp_min(1e-6)
    candidates = []
    with TemporaryDirectory() as folder:
        for seed in config['seeds']:
            trainer = Trainer(config)
            model, rank, epoch = trainer.fit(seed,(X-mean)/std,y,(V-mean)/std,v,
                                               mean,std,Path(folder))
            candidates.append((rank, seed, epoch, model.export(mean,std), trainer.history))
    rank,seed,epoch,weights,history = max(candidates,key=lambda x:x[0])
    return dict(weights=weights, history=history, seed=seed, epoch=epoch, val_f1=rank[0],
                seconds=round(perf_counter()-start,3),train=len(train),validation=len(valid))


def evaluate(model, rows):
    test = [r for r in rows if r['split']=='test']
    X,y,*_ = tensors(test)
    y = y.tolist()
    guess = [s>=.5 for s in model.scores(X.tolist())]
    hits = sum(a and b for a,b in zip(y,guess))
    correct = sum(a==b for a,b in zip(y,guess))
    failures, warnings = sum(y), sum(guess)
    return dict(n=len(y),correct=correct,accuracy=correct/max(1,len(y)),
                caught=hits,failures=int(failures),false_alarms=warnings-hits,
                recall=hits/failures if failures else 0.0,
                f1=2*hits/(failures+warnings) if failures+warnings else 0.0)


def run(config=None, output=None):
    config = config or load_config('sliding')
    output = output or ROOT/'checkpoints'
    torch.set_num_threads(1)
    original=json.loads((ROOT/'data/synthetic/experiment.json').read_text())
    rolling=list(rolling_examples())
    # Warm up optimizer and runtime before timing both 3-seed fits.
    torch.optim.Adam([torch.nn.Parameter(torch.ones(1))])
    baseline = load_config('original')
    old=fit(original, baseline)
    if output != ROOT/'checkpoints':
        (output/'original-config.json').write_text(json.dumps(baseline, indent=2))
    elif old['weights'] != json.loads((ROOT/'checkpoints/demo.json').read_text())['weights']:
        raise ValueError('Original weights changed. Run python3 main.py train before comparing.')
    new=fit(rolling, config)
    stats=[]
    for name,pkg,model in [('Basic rules',None,RuleBasedModel()),
                           ('Enhanced rules',None,RuleBasedModel(True)),
                           ('Original MLP',old,PortableMLP(old['weights'])),
                           ('Sliding MLP',new,PortableMLP(new['weights']))]:
        row=dict(name=name,first=evaluate(model,original),rolling=evaluate(model,rolling))
        if pkg:
            row.update({k:v for k,v in pkg.items() if k!='weights'})
            start=perf_counter()
            for i in range(10000):
                review(rolling[i%len(rolling)],model)
            row['ms']=round((perf_counter()-start)/10,4)
        print(row,flush=True)
        stats.append(row)
    (output/'sliding.json').write_text(json.dumps(
        dict(weights=new['weights'],stats=stats),indent=2))


if __name__=='__main__':
    run()
