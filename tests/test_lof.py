import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from opendecoy.lof import fit_lof,novelty_scores,compare_rankings

class LOFTest(unittest.TestCase):
    def test_novelty_direction_and_reproducibility(self):
        rng=np.random.default_rng(41);train=rng.normal(size=(400,2))*.2
        query=np.array([[0.,0.],[10.,10.]])
        m=fit_lof(train,20,'euclidean')
        self.assertTrue(m.novelty)
        s=novelty_scores(m,query)
        self.assertGreater(s[1],s[0])
        np.testing.assert_allclose(s,novelty_scores(fit_lof(train,20,'euclidean'),query))
    def test_neighborhood_and_finite_guard(self):
        for x,k in [(np.ones((5,2)),5),(np.array([[1,np.nan],[2,3],[3,4]]),2)]:
            with self.assertRaises(ValueError):fit_lof(x,k,'manhattan')
    def test_rank_metrics(self):
        a=np.arange(200);r=compare_rankings(a,a)
        self.assertAlmostEqual(r['top100_overlap'],1.)
        self.assertAlmostEqual(r['spearman'],1.)
        r=compare_rankings(a,-a)
        self.assertEqual(r['top100_overlap'],0.)
        self.assertAlmostEqual(r['spearman'],-1.)
if __name__=='__main__':unittest.main()
