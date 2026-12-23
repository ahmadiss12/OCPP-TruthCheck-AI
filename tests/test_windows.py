import unittest
from datetime import datetime, timedelta, timezone
from src.windows import SlidingWindow
from src.prediction import load_model


def timeline(seconds=481, reason='PowerLoss', gap=False):
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    rows = [['Charging', 100*j, 6] for j in range(seconds//60)]
    if gap:
        rows[0] = None
    session = dict(start_time=start, end_time=start+timedelta(seconds=seconds),
                   name='Sample', reason=reason, minutes=rows)
    return list(SlidingWindow.replay(session, load_model()[0]))


class WindowTests(unittest.TestCase):
    def test_windows(self):
        self.assertEqual([p['minute'] for p in timeline()], [5, 6, 7, 8])
        self.assertEqual(len(timeline(480)), 3)
        self.assertEqual(timeline(299), [])

    def test_outcome(self):
        self.assertEqual(timeline(320)[0]['outcome'], 'PowerLoss in 20 s')
        self.assertEqual(timeline(601)[0]['outcome'], 'No stop in 5 min')
        self.assertEqual(timeline(600)[0]['outcome'], 'PowerLoss in 300 s')

    def test_no_future_inputs(self):
        self.assertEqual(timeline(320)[0]['score'], timeline(751, 'Other')[0]['score'])

    def test_gap(self):
        series = timeline(gap=True)
        self.assertIsNone(series[0]['score'])
        self.assertIsNotNone(series[1]['score'])
