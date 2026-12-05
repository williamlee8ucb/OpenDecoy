import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from opendecoy.features import FEATURES,summarize_pitch,attach_feature_rows
from opendecoy.preprocessing import fit_preprocessor,transform


def trajectory(t,x,z,fps=60):
    return pd.DataFrame({'frame_idx':np.asarray(t)*fps,'fps':fps,'release_s':0.,
                         'x_in':x,'z_in':z,'y_depth_ft':-1.75})


class FeaturesTest(unittest.TestCase):
    def test_stationary_glove_is_valid(self):
        t=np.linspace(-2,-.3,103); f=summarize_pitch(trajectory(t,np.ones(len(t))*4,np.ones(len(t))*30))
        self.assertEqual(f['observed_path_in'],0)
        self.assertEqual(f['stationary_time_fraction'],1)
        self.assertEqual(f['net_dx_in'],0)
        self.assertEqual(f['late_dx_in'],0)

    def test_units_and_linear_motion(self):
        t=np.linspace(-2,-.3,103); f=summarize_pitch(trajectory(t,10*t,np.ones(len(t))*30))
        self.assertAlmostEqual(f['net_dx_in'],17)
        self.assertAlmostEqual(f['observed_path_in'],17)
        self.assertAlmostEqual(f['mean_speed_in_s'],10)
        self.assertAlmostEqual(f['max_speed_in_s'],10)
        self.assertEqual(f['stationary_time_fraction'],0)
        # Translating position shifts medians, not motion features.
        b=summarize_pitch(trajectory(t,10*t+100,np.ones(len(t))*50))
        self.assertAlmostEqual(b['mean_speed_in_s'],f['mean_speed_in_s'])
        self.assertAlmostEqual(b['median_x_in']-f['median_x_in'],100)

    def test_gap_not_bridged(self):
        t=np.r_[np.arange(-2,-1.2,.02),np.arange(-1.,-.3,.02)]
        x=np.where(t<-1.1,0.,100.)
        f=summarize_pitch(trajectory(t,x,np.ones(len(t))*30))
        self.assertEqual(f['observed_path_in'],0)
        self.assertEqual(f['max_speed_in_s'],0)
        self.assertEqual(f['net_dx_in'],100)

    def test_invalid_duplicate_and_low_coverage(self):
        t=np.linspace(-2,-.3,103); g=trajectory(t,t,t)
        with self.assertRaises(ValueError): summarize_pitch(pd.concat([g,g.iloc[[0]]]))
        with self.assertRaises(ValueError): summarize_pitch(g.iloc[:5])
        # Missing observations are explicitly dropped, not zero-filled.
        g.loc[50,'x_in']=np.nan
        self.assertEqual(summarize_pitch(g)['window_n'],102)

    def test_release_alignment_and_frame_rate(self):
        t=np.linspace(-2,-.3,103); g=trajectory(t,t,t)
        a=summarize_pitch(g)
        # Same seconds using different FPS and an arbitrary clip-time origin.
        g['fps']=120.;g['release_s']=5.;g['frame_idx']=(t+5)*120
        b=summarize_pitch(g)
        for f in FEATURES:
            if f=='peak_speed_time_s': continue # equal-speed tie can move under roundoff
            self.assertAlmostEqual(a[f],b[f])

    def test_missing_late_window(self):
        t=np.linspace(-2,-.85,70); f=summarize_pitch(trajectory(t,t,t))
        self.assertFalse(f['late_available'])
        self.assertTrue(np.isnan(f['late_dx_in']))


class PreprocessingTest(unittest.TestCase):
    def table(self):
        rows=[]
        for i,(split,v) in enumerate([('train',0.),('train',2.),('validation',100.),('test',1000.)]):
            rows.append(dict(game_pk=i,play_id=str(i),split=split,feature_status='eligible',**{f:v for f in FEATURES}))
        return pd.DataFrame(rows)

    def test_training_only_fit_and_frozen_transform(self):
        table=self.table();state=fit_preprocessor(table)
        self.assertEqual(state['mean'],[1.]*len(FEATURES))
        self.assertEqual(state['scale'],[1.]*len(FEATURES))
        mutated=table.copy();mutated.loc[mutated.split.ne('train'),FEATURES]=-999999
        self.assertEqual(state,fit_preprocessor(mutated))
        np.testing.assert_allclose(transform(table,state)[:,0],[-1,1,99,999])
        self.assertEqual(state['fit_game_ids'],[0,1])

    def test_imputation_constants_and_exclusions(self):
        table=self.table(); table.loc[0,['late_dx_in','late_dz_in']]=np.nan
        state=fit_preprocessor(table)
        self.assertEqual(state['impute_median'][FEATURES.index('late_dx_in')],2.)
        np.testing.assert_allclose(transform(table,state)[:2,[-2,-1]],0)
        table.loc[:1,'late_dx_in']=np.nan
        with self.assertRaises(ValueError):fit_preprocessor(table)
        table=self.table();table.loc[:1,FEATURES]=7
        state=fit_preprocessor(table)
        self.assertEqual(len(state['constant_features']),len(FEATURES))

if __name__=='__main__':unittest.main()
