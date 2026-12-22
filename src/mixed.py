# Project team: Ahmad Ismail and Omar Beainy
"""Private retrospective comparison. No field weights or readings are exported."""
import sys
from pathlib import Path
import torch
from .compare import fit, rolling_examples
from .medco import MedcoParser
from .workbook import LogWorkbook
from .models import PortableMLP
from .prediction import review
from .windows import SlidingWindow
from . import ROOT
from .config import load_config
import json


def field_examples(data, baseline):
    for sheet in (1, 2):
        parsed = MedcoParser().parse(LogWorkbook.rows(data, sheet))
        for session in parsed['sessions']:
            if 'minutes' not in session:
                continue
            for p in SlidingWindow.replay(session, baseline):
                if p['score'] is None:
                    continue
                if p['outcome'] == 'No stop in 5 min':
                    label = 0
                elif p['outcome'].startswith('PowerLoss in '):
                    label = 1
                else:
                    continue  # Unknown or Local in the horizon
                m = p['minute']
                yield dict(name=f"S{sheet} / {session['name']}", label=label,
                           split='train', readings=session['minutes'][m-5:m])


def run(path, config=None, output=None):
    config = config or load_config('mixed')
    output = output or ROOT/'checkpoints'
    torch.set_num_threads(1)
    base = PortableMLP(json.loads((ROOT/'checkpoints/sliding.json').read_text())['weights'])
    public = [r for r in rolling_examples() if r['split']!='test']
    field = list(field_examples(Path(path).read_bytes(), base))
    names = sorted(set(r['name'] for r in field))
    if len(names)<2:
        raise ValueError('Need at least two eligible sessions.')
    print('Sessions', len(names), 'windows', len(field), 'positives',sum(r['label'] for r in field))
    # Refit for every session, leaving all of its readings out together.
    # Keep aggregate counts only. Neither logs nor individual predictions are exported.
    from .thresholds import summarize
    scored = []
    for name in names:
        other = [r for r in field if r['name'] != name]
        test = [r for r in field if r['name'] == name]
        mixed = PortableMLP(fit(public + other, config)['weights'])
        for label in (1,0):
            block = [r for r in test if r['label']==label]
            if not block:
                continue
            metrics=[]
            by_model={}
            for key,model in (('baseline',base),('mixed',mixed)):
                scores=[review(r,model)['score'] for r in block]
                by_model[key]=scores
                metrics.append((max(scores),sum(x>=.5 for x in scores)))
            # The threshold lab reads the mixed model's held-out scores only.
            scored.extend((name,label,s) for s in by_model['mixed'])
            print(name, 'target',label,'count',len(block),'(max score, alerts), baseline then mixed',metrics,flush=True)

    report = summarize(scored)
    (output/'experiment.json').write_text(json.dumps(report))
    print('Saved private threshold counts in', output)


if __name__=='__main__':
    run(sys.argv[1])
