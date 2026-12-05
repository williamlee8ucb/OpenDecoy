import sys,unittest,copy
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
from opendecoy.features import FEATURES,attach_feature_rows
from opendecoy.preprocessing import fit_preprocessor,transform
from opendecoy.contracts import validate_development_inputs,reserve_run_paths

class ReviewRegressions(unittest.TestCase):
    def records(self):
        return pd.DataFrame([dict(game_pk=i,play_id=str(i),split=('train' if i<2 else 'validation'),feature_status='eligible',exclusion_reason='',**{f:float(i) for f in FEATURES}) for i in range(3)])
    def inputs(self):
        raw=self.records();state=fit_preprocessor(raw)
        scaled=raw[['game_pk','play_id','split']].copy();scaled[FEATURES]=transform(raw,state)
        splits=pd.DataFrame({'game_pk':[0,1,2,3],'split':['train','train','validation','test']})
        return scaled.iloc[:2].copy(),scaled.iloc[2:].copy(),splits,state
    def test_missing_feature_record_is_excluded(self):
        base=self.records().drop(columns=FEATURES)
        row={'game_pk':0,'play_id':'0',**{f:1. for f in FEATURES}}
        result=attach_feature_rows(base,[row])
        self.assertEqual(list(result.feature_status),['eligible','excluded','excluded'])
        self.assertEqual(result.loc[1,'exclusion_reason'],'missing_feature_record')
        self.assertTrue(result.loc[1:,FEATURES].isna().all().all())
    def test_all_failed_or_absent_extractions_keep_schema(self):
        base=self.records().drop(columns=FEATURES)
        for rows in [[],[{'game_pk':0,'play_id':'0','feature_failure':'bad_window'}]]:
            r=attach_feature_rows(base,rows)
            self.assertTrue(set(FEATURES)<=set(r.columns))
            self.assertTrue(r.feature_status.eq('excluded').all())
    def test_cannot_impute_missing_trajectory_or_excluded_row(self):
        t=self.records();s=fit_preprocessor(t)
        t.loc[2,FEATURES]=np.nan
        with self.assertRaisesRegex(ValueError,'Missing/nonfinite'):transform(t.iloc[[2]],s)
        t=self.records();t.loc[2,'feature_status']='excluded'
        with self.assertRaisesRegex(ValueError,'Only eligible'):transform(t.iloc[[2]],s)
    def test_malformed_state_fails(self):
        t=self.records();s=fit_preprocessor(t)
        for mutate in [lambda x:x.update(scale=[1.]),lambda x:x['scale'].__setitem__(0,0.),lambda x:x['mean'].__setitem__(0,float('nan'))]:
            bad=copy.deepcopy(s);mutate(bad)
            with self.assertRaises(ValueError):transform(t,bad)
    def test_valid_development_inputs(self):
        validate_development_inputs(*self.inputs())
    def test_duplicate_keys_fail(self):
        t,v,s,p=self.inputs();v=pd.concat([v,v])
        with self.assertRaisesRegex(ValueError,'duplicate'):validate_development_inputs(t,v,s,p)
    def test_unknown_or_test_game_cannot_be_validation(self):
        for game in [3,999]:
            t,v,s,p=self.inputs();v.loc[:,'game_pk']=game
            with self.assertRaisesRegex(ValueError,'wrong or unknown'):validate_development_inputs(t,v,s,p)
    def test_mismatched_training_cohort_fails(self):
        t,v,s,p=self.inputs();p['fit_pitch_keys_sha256']='wrong'
        with self.assertRaisesRegex(ValueError,'different training cohort'):validate_development_inputs(t,v,s,p)
    def test_conflicting_game_manifest_fails(self):
        t,v,s,p=self.inputs();s=pd.concat([s,s.iloc[[0]]])
        with self.assertRaisesRegex(ValueError,'one valid'):validate_development_inputs(t,v,s,p)
    def test_existing_run_cannot_be_overwritten(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            out,models=reserve_run_paths(d,'first')
            sentinel=out/'result.txt';sentinel.write_text('frozen')
            with self.assertRaises(FileExistsError):reserve_run_paths(d,'first')
            self.assertEqual(sentinel.read_text(),'frozen')
            with self.assertRaises(ValueError):reserve_run_paths(d,'../escape')
            other,_=reserve_run_paths(d,'second')
            self.assertNotEqual(other,out)

if __name__=='__main__':unittest.main()
