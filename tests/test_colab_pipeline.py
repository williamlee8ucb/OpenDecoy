import sys,unittest,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from opendecoy.colab_pipeline import selected_games,score_fingerprint
import pandas as pd

class NotebookContracts(unittest.TestCase):
    def config(self):
        return {'games':[{'game_pk':i,'split':s} for s,nums in [('train',range(1,6)),('validation',range(6,11)),('test',range(11,14))] for i in nums]}
    def test_both_modes_preserve_test(self):
        c=self.config()
        for mode in ['smoke','reproduce']:
            g=selected_games(c,mode)
            self.assertFalse(set(g.game_pk)&{11,12,13})
            self.assertEqual(set(g.split),{'train','validation'})
        self.assertEqual(len(selected_games(c,'smoke')),6)
        with self.assertRaises(ValueError):selected_games(c,'test')
    def test_score_fingerprint_is_pitch_key_aligned(self):
        x=pd.DataFrame({'game_pk':[2,1],'play_id':['a','b'],'anomaly_score':[1.2,1.4]})
        self.assertEqual(score_fingerprint(x),score_fingerprint(x.iloc[::-1]))
        x.loc[0,'anomaly_score']=2.0
        y=x.copy();y.loc[0,'anomaly_score']=1.2
        self.assertNotEqual(score_fingerprint(x),score_fingerprint(y))
if __name__=='__main__':unittest.main()
