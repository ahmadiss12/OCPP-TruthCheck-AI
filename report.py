# Project team: Ahmad Ismail and Omar Beainy
"""Summarize the last completed training run for a classroom presentation."""
from statistics import mean
import json
from src import ROOT
from src.models import PortableMLP
from src.prediction import review
from src.replayer import SessionReplayer


def write_report():
    package = json.loads((ROOT/'checkpoints/demo.json').read_text())
    rows = package['results']
    model = PortableMLP(package['weights'])
    samples = json.loads((ROOT/'examples/3_sessions.json').read_text())
    replay = SessionReplayer()
    paths = ['precision', 'recall', 'f1', 'pr_auc',
             'false_alarms', 'alarms_per_observed_charger_day']
    avg = {k: mean(r[k] for r in rows[2:]) for k in paths}
    delta = avg['f1']-rows[0]['f1']
    lines = [
        '# OCPP TruthCheck AI  /  Demo results', '',
        'At minute five, we use the messages received so far to predict an unexpected stop. '
        'The public logs contain no confirmed fault stops. We simulated failures and recoveries to test the pipeline. '
        'These results apply to this exercise only.', '',
        '## Three examples to present', '']
    for i, sample in enumerate(samples, 1):
        r = review(sample, model)
        known = replay.reveal(sample)
        lines.extend([f"### {i}. {r['name']}  /  {r['prediction']}", '',
                      f"Failure score **{r['score']:.3f}**. Observed meter gain **{r['features']['gain_kwh']:.3f} kWh**. "
                      + '. '.join(r['observations'])+'.', '', r['action'], '', known['info'], ''])
    lines.extend(['## Results on chargers 6, 7 and 8', '',
                  'We used 100 training examples, 26 validation examples and 38 test examples. '
                  'The test set contains 19 public examples and 19 simulated variations, including 13 simulated failures. '
                  'Each public example and its variation stayed in the same split.', '', '| Method | Precision | Recall | F1 | PR-AUC | False alarms | Alerts in error per charger-day |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for r in rows+[dict(avg, method='MLP mean', seed=None)]:
        label = r['method']+(f" seed {r['seed']}" if r['seed'] else '')
        lines.append('| '+label+' | '+' | '.join(f'{r[k]:.3f}' for k in paths)+' |')
    lines.extend(['',
                  f"The mean F1 difference from the basic rules is **{delta:+.3f}**. "
                  f"The course target was +0.100. The difference from the enhanced rules is **{avg['f1']-rows[1]['f1']:+.3f}**. "
                  f"The app uses seed {package['seed']}, selected by validation F1 and then validation loss.", '',
                  'PR-AUC uses stepwise average precision with tied scores grouped. A charger-day is one charger on one observed UTC date. '
                  'The simulated variations reuse the date of their public source, so these are classroom counts rather than an estimate of service volume.', '',
                  '## False alarms by charger and day', '',
                  '| Charger / day | Basic | Enhanced | Seed 1 | Seed 2 | Seed 3 |', '|---|---:|---:|---:|---:|---:|'])
    for key in sorted(rows[0]['alarms_by_charger_day']):
        lines.append('| '+key+' | ' +
                     ' | '.join(str(r['alarms_by_charger_day'][key]) for r in rows)+' |')
    lines.extend(['', '## Where predictions can go wrong', '',
                  'For P021 and P021-S the first five minutes are identical. Only the second example has an assigned late failure. '
                  'Both must receive the same score. A correct warning is therefore impossible for one of these two examples at this cutoff. '
                  'Inspect the complete session before concluding that the hardware failed.', '',
                  'The model score is uncalibrated. A high score is a reason to inspect the logs. '
                  'A low score does not guarantee completion. Real evaluation requires approved MEDCO logs with reliable stop labels and time of receipt.', '',
                  'Public sample source: [Hivemind Technologies, Data Engineering Challenge](https://github.com/HivemindTechnologies/data-engineering-challenge).'])
    (ROOT/'Demo-results.md').write_text('\n'.join(lines)+'\n', encoding='utf8')


if __name__ == '__main__':
    write_report()
