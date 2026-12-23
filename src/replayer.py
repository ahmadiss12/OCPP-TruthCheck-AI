"""Known demo outcomes remain separate from the inputs."""
import json
from . import ROOT


class SessionReplayer:
    """Look up later outcomes only for unchanged examples after prediction."""

    def __init__(self):
        records = json.loads((ROOT/'data/synthetic/experiment.json').read_text())
        public = json.loads((ROOT/'data/processed/sessions.json').read_text())
        self._library = []
        for row in records:
            if row['split'] != 'test':
                continue
            item = dict(name=row['charger']+' / '+row['name'], readings=row['readings'])
            if row['kind'] == 'public':
                session = public[int(row['name'][1:])-1]
                info = (f"Public log. The session delivered {session['net_wh']/1000:.2f} kWh "
                        f"over {session['seconds']/60:.1f} minutes. Stop reason: {row['outcome']}. "
                        "Positive energy is our success proxy. The driver's target is unknown.")
            else:
                info = f"Simulation. Scenario: {row['kind']}. {row['outcome']}."
            self._library.append(dict(sample=item, source='Public' if row['kind'] == 'public' else 'Simulated',
                                      info=info, label=row['label']))

    def library(self):
        return [dict(sample=r['sample'], source=r['source']) for r in self._library]

    def reveal(self, sample):
        return next((dict(info=r['info'], label=r['label']) for r in self._library
                     if sample == r['sample']), None)
