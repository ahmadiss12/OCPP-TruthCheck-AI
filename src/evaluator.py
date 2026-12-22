# Project team: Ahmad Ismail and Omar Beainy
"""Compute classification metrics and false alarms on held-out chargers."""
from collections import Counter
import torch


class Evaluator:
    @staticmethod
    def metrics(y, scores):
        p = scores >= .5
        actual = y.bool()
        tp = (p & actual).sum()
        precision = tp/p.sum().clamp_min(1)
        recall = tp/actual.sum().clamp_min(1)
        f1 = 2*tp/(p.sum()+actual.sum()).clamp_min(1)
        # Stepwise PR area (average precision), grouping tied scores.
        values, ids = scores.sort(descending=True)
        hits = y[ids].cumsum(0)
        ends = torch.cat([values[1:] != values[:-1], torch.tensor([True])])
        prec = (hits/torch.arange(1, len(y)+1))[ends]
        rec = hits[ends]/actual.sum().clamp_min(1)
        area = (prec*torch.diff(rec, prepend=torch.zeros(1))).sum()
        return dict(precision=float(precision), recall=float(recall), f1=float(f1), pr_auc=float(area))

    def evaluate(self, model, X, y, rows):
        scores = torch.as_tensor(model.scores(X), dtype=torch.float32)
        report = self.metrics(y, scores)
        counts = Counter({(r['charger'], r['date']): 0 for r in rows})
        for r, s in zip(rows, scores):
            counts[r['charger'], r['date']] += int(s >= .5 and r['label'] == 0)
        report['false_alarms'] = sum(counts.values())
        report['alarms_by_charger_day'] = {' / '.join(key): n for key, n in counts.items()}
        report['alarms_per_observed_charger_day'] = sum(counts.values())/len(counts)
        return report
