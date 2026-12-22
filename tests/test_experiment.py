# Project team: Ahmad Ismail and Omar Beainy
import unittest
import json
from src import ROOT
from src.thresholds import summarize


class ExperimentTests(unittest.TestCase):
    def test_threshold_includes_equality(self):
        self.assertEqual(summarize([('a',1,.24)])['counts'],
                         {'0':[1,0,0,0,0], '241':[0,0,0,1,0]})

    def test_repeats_and_privacy(self):
        report = summarize([('secret',0,.25), ('secret',0,.26), ('other',1,.32)])
        self.assertEqual(report['counts']['0'], [1,2,0,0,1])
        self.assertNotIn('secret', str(report))

    def test_slider_matches_direct_count(self):
        rows = [('a',1,.24895), ('b',0,.2293), ('b',0,.241), ('c',1,.8)]
        counts = summarize(rows)['counts']
        for i in range(1001):
            if str(i) in counts:
                tp,fp,tn,fn,n = counts[str(i)]
            self.assertEqual(tp+fp,sum(s>=i/1000 for _,_,s in rows))
            self.assertEqual(tp+fp+tn+fn,len(rows))
            self.assertEqual(n,int(i<=241))

    def test_saved_curves(self):
        stats = json.loads((ROOT/'checkpoints/sliding.json').read_text())['stats']
        for model in stats[2:]:
            h = model['history']
            self.assertEqual([p['epoch'] for p in h],list(range(1,16)))
            for p in h:
                self.assertTrue(0<=p['accuracy']<=1 and 0<=p['val_accuracy']<=1)
                self.assertTrue(p['loss']>=0 and p['val_loss']>=0)
