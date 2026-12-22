# Project team: Ahmad Ismail and Omar Beainy
"""Run python3 -m unittest -v to verify the saved model and replay data."""
import json
from copy import deepcopy
import unittest
from src.prediction import predict, load_model
from src.replayer import SessionReplayer
from src import ROOT
from src.entities import ChargingSession
from src.features import features
from src.models import RuleBasedModel as Rules, PortableMLP


def read(path):
    return json.loads((ROOT / path).read_text())


class TruthCheckTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.package = load_model()
        cls.rows = read("data/synthetic/experiment.json")
        cls.demo = read("examples/3_sessions.json")

    def test_public_extraction(self):
        records = read("data/processed/sessions.json")
        self.assertEqual(len(records), 104)
        self.assertEqual(len({(s['charger'], s['start']) for s in records}), 104)
        valid = [s for s in records if s['seconds'] > 300 and s['net_wh'] > 0
                 and all(s['minutes'][:5])]
        self.assertEqual(len(valid), 82)
        self.assertEqual(len(self.rows), 164)
        for r in self.rows:
            if r['kind'] == 'public':
                session = records[int(r['name'][1:])-1]
                self.assertEqual(session['minutes'][:5], r['readings'])
                self.assertEqual(r['label'], 0)

    def test_splits_and_labels(self):
        seen = set()
        for split, total, faults in [('train', 100, 35), ('validation', 26, 9), ('test', 38, 13)]:
            part = [r for r in self.rows if r['split'] == split]
            chargers = {r['charger'] for r in part}
            self.assertFalse(seen & chargers)
            seen.update(chargers)
            self.assertEqual(len(part), total)
            self.assertEqual(sum(r['label'] for r in part), faults)
            for r in part:
                self.assertEqual(
                    int(r['outcome'] == 'Simulated unexpected stop at minute 6'), r['label'])

    def test_prediction_never_uses_labels(self):
        a = deepcopy(self.rows[0])
        b = dict(a, label=1-a['label'], outcome='changed after five minutes', date='unknown')
        left, right = predict([a, b], self.model)
        self.assertEqual(left, right)

    def test_replay(self):
        replay = SessionReplayer()
        self.assertEqual(len(replay.library()), 38)
        self.assertEqual([replay.reveal(s)['label'] for s in self.demo], [0, 1, 0])
        edited = deepcopy(self.demo[0])
        edited['readings'][0][2] = 18.5
        self.assertIsNone(replay.reveal(edited))

    def test_features_and_rules(self):
        X = [features(ChargingSession.parse(r)) for r in self.demo]
        self.assertEqual(X[1][3], 2)
        self.assertEqual(X[2][2:4], [0, 0])
        self.assertEqual(Rules().scores(X), [0, 0, 0])
        self.assertEqual(Rules(True).scores(X), [0, 1, 0])
        lost = deepcopy(self.demo[0])
        lost['readings'][1:3] = [None, None]
        self.assertEqual(features(ChargingSession.parse(lost))[1:4], [2, 0, 0])

    def test_batch_predictions(self):
        for n in [1, 2, 3]:
            batch = read(f'examples/{n}_sessions.json') if n > 1 else self.demo[:1]
            result = predict(batch, self.model)
            self.assertEqual(len(result), n)
            self.assertTrue(all(0 <= r['score'] <= 1 for r in result))
        self.assertEqual([r['prediction'] for r in predict(self.demo, self.model)],
                         ['Likely success', 'Likely failure', 'Likely success'])

    def test_invalid_data(self):
        for batch in [None, [], self.demo*2, [{}], [dict(name='missing', readings=[None]*5)]]:
            with self.assertRaises(ValueError):
                predict(batch, self.model)
        for value in [-1, 0, '10', float('nan'), float('inf')]:
            edited = deepcopy(self.demo[0])
            edited['readings'][4][1] = value
            with self.assertRaises(ValueError):
                predict([edited], self.model)

    def test_export(self):
        portable = PortableMLP(self.package['weights'])
        X = [features(ChargingSession.parse(r)) for r in self.rows]
        for a, b in zip(self.model.scores(X), portable.scores(X)):
            self.assertAlmostEqual(a, b, places=5)


if __name__ == '__main__':
    unittest.main()
