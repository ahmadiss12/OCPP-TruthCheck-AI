# Project team: Ahmad Ismail and Omar Beainy
"""Aggregate held-out results at each dashboard slider position."""
def summarize(scored):
    totals = {}
    for step in range(1001):
        cutoff = step/1000
        tp = fp = tn = fn = 0
        affected = set()
        for session, label, score in scored:
            if score >= cutoff:
                if label:
                    tp += 1
                else:
                    fp += 1
                    affected.add(session)
            elif label:
                fn += 1
            else:
                tn += 1
        # Save only positions at which any count changes.
        point = [tp, fp, tn, fn, len(affected)]
        if step == 0 or point != previous:
            totals[str(step)] = point
        previous = point
    return dict(counts=totals, sessions=len({s for s, _, _ in scored}))


def load_report(root, model):
    """Use the private report if available or fall back to 38 classroom cases."""
    import json
    from .prediction import review
    path = root/'checkpoints/experiment.json'
    if path.exists():
        return dict(json.loads(path.read_text()), classroom=False)
    records = json.loads((root/'data/synthetic/experiment.json').read_text())
    scores = [(r['name'], r['label'], review(r, model)['score'])
              for r in records if r['split'] == 'test']
    return dict(summarize(scores), classroom=True)
