"""Replay one transaction. Only five readings reach the existing model."""
from datetime import timedelta
from .prediction import review


class SlidingWindow:
    @staticmethod
    def replay(session, model):
        start = session['start_time']
        end = session['end_time']
        rows = session['minutes']
        for minute in range(5, len(rows)+1):
            cutoff = start + timedelta(minutes=minute)
            if cutoff >= end:
                break
            readings = rows[minute-5:minute]
            point = dict(minute=minute, utc=cutoff.isoformat(), score=None,
                         gain=None, power=None, outcome='Unknown')
            if all(readings):
                try:
                    sample = dict(name=session['name'], readings=readings)
                    if isinstance(model, dict):
                        scores = {key: review(sample, net) for key, net in model.items()}
                        point['scores'] = {k:r['score'] for k,r in scores.items()}
                        result = scores['original']
                    else:
                        result = review(sample, model)
                except ValueError:
                    pass
                else:
                    point.update(score=result['score'], gain=result['features']['gain_kwh'],
                                 power=readings[-1][2])
            # Historical comparison only. A stop is never a model input.
            if end > cutoff + timedelta(minutes=5):
                point['outcome'] = 'No stop in 5 min'
            elif session['reason'] == 'PowerLoss':
                point['outcome'] = 'PowerLoss in '+str(int((end-cutoff).total_seconds()))+' s'
            else:
                point['outcome'] = 'Stop · '+session['reason']
            yield point


def add_scores(audit, model):
    for session in audit['sessions']:
        if 'minutes' in session:
            session['timeline'] = list(SlidingWindow.replay(session, model))
            for key in ('minutes', 'start_time', 'end_time'):
                del session[key]
    return audit
