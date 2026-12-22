# Project team: Ahmad Ismail and Omar Beainy
import json
import unittest
from src import ROOT
from src.models import PortableMLP
from src.prediction import review
from src.medco import MedcoParser
from src.windows import add_scores
from tests.test_medco import example


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.new = json.loads((ROOT/'checkpoints/sliding.json').read_text())
        self.old = json.loads((ROOT/'checkpoints/demo.json').read_text())

    def test_score_switch(self):
        models = dict(original=PortableMLP(self.old['weights']),
                      sliding=PortableMLP(self.new['weights']))
        r = add_scores(MedcoParser().parse(example()), models)['sessions'][0]
        for k, model in models.items():
            self.assertEqual(r['timeline'][0]['scores'][k], review(r['sample'], model)['score'])

    def test_metrics(self):
        for model in self.new['stats']:
            for key in ['first','rolling']:
                x = model[key]
                self.assertAlmostEqual(x['accuracy'],x['correct']/x['n'])
                self.assertEqual(x['n']-x['correct'], x['failures']-x['caught']+x['false_alarms'])
