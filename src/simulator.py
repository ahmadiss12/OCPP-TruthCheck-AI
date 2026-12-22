# Project team: Ahmad Ismail and Omar Beainy
"""Generate the original public and simulated exercise only."""
import csv
import json
import random
from collections import Counter, defaultdict
from copy import deepcopy
from . import ROOT
from .entities import ChargingSession
from .labeling import SessionLabeler


def group(c):
    if c == 'charger3':
        return 'validation'
    if c in ('charger6', 'charger7', 'charger8'):
        return 'test'
    return 'train'


class SessionSimulator:
    @staticmethod
    def simulate(rows, kind):
        a = deepcopy(rows)
        if kind == 'lost':
            a[2:4] = [None, None]
        elif kind == 'freeze':
            for i in (3, 4):
                a[i][1] = a[2][1]
        elif kind == 'mismatch':
            for i in (2, 3):
                a[i][2] = 0
        elif kind == 'combined':
            a[1] = None
            a[3][1] = a[2][1]
            a[3][2] = 0
        elif kind == 'pause':
            a[2] = ['Paused', a[1][1], 0]
        elif kind == 'recovery':
            a[2][2] = 0
        elif kind == 'brief loss':
            a[3] = None
        return a

    @classmethod
    def build(cls):
        sessions = json.loads((ROOT/'data/processed/sessions.json').read_text())
        groups = defaultdict(list)
        with (ROOT/'data/processed/public_104.csv').open('w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'charger', 'start_utc', 'duration_sec', 'stop_reason', 'net_Wh', 'eligibility'] +
                            [f'{field}_{i}' for i in range(1, 6) for field in ('status', 'Wh', 'kW')])
            for i, s in enumerate(sessions, 1):
                rows = s['minutes'][:5]
                reason = 'included'
                if s['seconds'] <= 300:
                    reason = 'ended by cutoff'
                elif s['net_wh'] <= 0:
                    reason = 'no confirmed energy gain'
                elif not all(rows):
                    reason = 'incomplete prefix'
                ident = f'P{i:03}'
                writer.writerow([ident, s['charger'], s['start'], s['seconds'], s['reason'], s['net_wh'], reason] +
                                [v for r in rows+[None]*(5-len(rows)) for v in (r or ['', '', ''])])
                if reason == 'included':
                    groups[group(s['charger'])].append(dict(name=ident, charger=s['charger'], date=s['start'][:10],
                                                            split=group(s['charger']), readings=rows, label=0, kind='public', outcome=s['reason']))
        records = []
        rng = random.Random(56)
        for split, items in groups.items():
            rng.shuffle(items)
            for j, item in enumerate(items):
                kind = ['freeze', 'mismatch', 'lost', 'combined', 'pause', 'recovery', 'brief loss',
                        'combined', 'lost', 'freeze', 'mismatch', 'recovered freeze', 'late fault'][j % 13]
                fault = SessionLabeler.simulated(kind)
                synthetic = dict(item, name=item['name']+'-S', kind=kind, label=int(fault),
                                 readings=cls.simulate(
                                     item['readings'], 'freeze' if kind == 'recovered freeze' else kind),
                                 outcome='Simulated unexpected stop at minute 6' if fault else 'Simulated normal finish')
                records.extend([item, synthetic])
        for item in records:
            ChargingSession.parse(item)
        (ROOT/'data/synthetic/experiment.json').write_text(json.dumps(records, indent=1))
        print(Counter((r['split'], r['label']) for r in records))
        with (ROOT/'data/synthetic/review_30.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['name', 'source_or_scenario', 'readings_status_Wh_kW',
                       'outcome', 'label', 'reviewer', 'agree', 'notes'])
            for split in groups:
                rows = [r for r in records if r['split'] == split]
                for label in [0, 1]:
                    for r in rng.sample([r for r in rows if r['label'] == label], 5):
                        w.writerow([r['name'], r['kind'], json.dumps(
                            r['readings']), r['outcome'], label, '', '', ''])
        demo = [next(r for r in records if r['split'] == 'test' and r['kind'] == kind and (
            kind != 'pause' or r['charger'] == 'charger8')) for kind in ['public', 'freeze', 'pause']]
        demo = [dict(name=r['charger']+' / '+r['name'], readings=r['readings']) for r in demo]
        for count in (2, 3):
            (ROOT/f'examples/{count}_sessions.json').write_text(json.dumps(demo[:count], indent=2))
