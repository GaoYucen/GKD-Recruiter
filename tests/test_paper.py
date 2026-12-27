import csv
import json
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'scripts'))
from paper_candidates import top_five


class PaperAssets(unittest.TestCase):
    def test_coverage_and_feasibility(self):
        info = ROOT/'paper'
        with (info/'reference.csv').open() as f:
            rows = list(csv.DictReader(f))
        keys = {(int(r['nodes']),r['method'],int(r['budget'])) for r in rows}
        self.assertEqual(len(rows),90)
        actions = json.loads((info/'selections.json').read_text())
        self.assertEqual(len(actions),30)
        for n in (3000,5000):
            split = np.load(info/f'split{n}.npz',allow_pickle=False)
            self.assertEqual(len(set(split['nodes'])),n)
            self.assertTrue(np.array_equal(np.sort(abs(split['edge_order'])),
                                           np.arange(1,len(split['edge_order'])+1)))
            workers = set(split['workers'])
            self.assertEqual(len(workers), n//10)
            tensors = np.load(info/f'weights{n}.npz',allow_pickle=False)
            self.assertEqual(tensors['workers'].shape[0],n//10)
            self.assertEqual(tensors['tasks'].shape[0],100)
            for name in tensors.files:
                self.assertTrue(np.isfinite(tensors[name]).all())
            for k in (25,50,75,100,150):
                for m in ('DegGreedy','ComGreedy','NDD','FastSelector','CELF','TSIM',
                          'MAIM','DQNSelector','GKD-Recruiter'):
                    self.assertIn((n,m,k),keys)
                for m in ('MAIM','DQNSelector','GKD-Recruiter'):
                    pairs = actions[f'{n}/{m}/{k}']
                    self.assertEqual(len(set(map(tuple,pairs))),k)
                    self.assertEqual(len(pairs),k)
                    self.assertTrue(all(u in workers and 0<=t<100 for u,t in pairs))
                    self.assertLessEqual(max(np.bincount([u for u,_ in pairs])),2)

    def test_ties_and_scores(self):
        rng = np.random.default_rng(42)
        q,a = rng.integers(0,4,size=(2,100,100)).astype(float)
        a[0] = 0
        a[1,2:] = 0
        result = top_five(q,a,np.arange(100))
        self.assertEqual(len(set(result)),500)
        scores = np.array([q[i,t]*a[i,t] for i,t in result]).reshape(100,5)
        np.testing.assert_array_equal(scores,np.sort(q*a,axis=1)[:,::-1][:,:5])


if __name__=='__main__':
    unittest.main()
