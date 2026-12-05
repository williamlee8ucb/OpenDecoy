"""Integration checks for the real phase-2 acquisition artifacts (no model fitting)."""
import hashlib, json, sys
from pathlib import Path
import pandas as pd
def main():
    root=Path(sys.argv[1]); out=root/'outputs/phase2'
    s=json.loads((out/'summary.json').read_text())
    g=pd.read_csv(out/'game-splits.csv'); eligible=pd.read_csv(out/'eligible-games.csv')
    assert g.game_pk.is_unique
    assert set(g.split)=={'train','validation','test'}
    assert .05 <= len(g)/len(eligible) <= .10
    assert set(g.game_pk)<=set(eligible.game_pk)
    assert set(g.month)==set(eligible.month)
    # Reconstruct both deterministic selection and partition allocation.
    expected=set()
    import math
    for _,m in eligible.groupby('month'):
        ordered=sorted(m.game_pk,key=lambda n:hashlib.sha256(f'{s["seed"]}:{n}'.encode()).hexdigest())
        expected.update(ordered[:max(1,math.ceil(len(ordered)*.05))])
    assert set(g.game_pk)==expected
    for _,m in g.groupby('month'):
        ids=sorted(m.game_pk,key=lambda n:hashlib.sha256(f'split:{s["seed"]}:{n}'.encode()).hexdigest())
        n=max(1,round(.15*len(ids)))
        for i,key in enumerate(ids):
            assert m.set_index('game_pk').loc[key,'split']==('test' if i<n else 'validation' if i<2*n else 'train')
    q=pd.read_csv(out/'pitch-quality.csv.gz')
    assert not q.duplicated(['game_pk','play_id']).any()
    assert len(q)==s['tracking_pitches']
    assert q.merge(g[['game_pk','split']],on='game_pk',suffixes=('_q','_g')).eval('split_q == split_g').all()
    assert q[q.status.eq('eligible')].window_detections.ge(10).all()
    assert q[q.status.eq('eligible')].window_span_s.ge(1).all()
    assert q[q.status.eq('eligible')].max_gap_s.le(.25).all()
    for f in json.loads((out/'download-manifest.json').read_text()):
        p=Path(f['path']); assert p.stat().st_size==f['bytes']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==f['sha256']
    print('PASS: game isolation, deterministic month sampling/splits, QC eligibility, pitch uniqueness, all file hashes')

if __name__ == "__main__":
    main()
