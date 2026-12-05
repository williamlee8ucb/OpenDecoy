"""Portable frozen-baseline execution; train/validation only, no parameter search."""
import concurrent.futures,hashlib,json,platform,resource,shutil,sys,time,urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
import joblib,sklearn
from .features import FEATURES,FEATURE_VERSION,summarize_pitch,attach_feature_rows
from .preprocessing import fit_preprocessor,transform
from .contracts import validate_development_inputs,reserve_run_paths
from .lof import fit_lof,novelty_scores


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def selected_games(config,mode):
    if mode not in {'smoke','reproduce'}:raise ValueError('Choose smoke or reproduce; final-test execution is not supported')
    games=pd.DataFrame(config['games'])
    if games.game_pk.duplicated().any() or set(games.split)!={'train','validation','test'}:
        raise ValueError('Invalid frozen split manifest')
    dev=games[games.split.isin(['train','validation'])].copy()
    if mode=='smoke':dev=dev.sort_values('game_pk').groupby('split',group_keys=False).head(3).copy()
    # Three whole games per role is a plumbing check, not the reviewed baseline.
    if set(dev.game_pk)&set(games[games.split.eq('test')].game_pk):raise ValueError('Final-test membership forbidden')
    return dev.sort_values('game_pk').reset_index(drop=True)


def acquire_inputs(config,data_root,games,download=False):
    data_root=Path(data_root);ids=set(games.game_pk.astype(str));needed=[]
    for f in config['files']:
        rel=Path(f['path'])
        if rel.is_absolute() or '..' in rel.parts:raise ValueError('Unsafe dataset path')
        if rel.name=='pbp_info.csv.gz' or (rel.parent.name=='glove_locations' and rel.name.split('.')[0] in ids):needed.append(f)
    found={Path(f['path']).name.split('.')[0] for f in needed if '/glove_locations/' in f['path']}
    if found!=ids:raise ValueError('Missing development games in frozen source manifest')
    def fetch(f):
        p=data_root/f['path']
        if not p.exists():
            if not download:raise FileNotFoundError(f'{p}: select download mode or provide the pinned existing cache')
            p.parent.mkdir(parents=True,exist_ok=True)
            url=f"https://huggingface.co/datasets/tomdoyo/open-command/resolve/{config['dataset_revision']}/{f['path']}?download=true"
            tmp=p.with_suffix(p.suffix+'.partial')
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(url,timeout=180) as response,tmp.open('wb') as out:shutil.copyfileobj(response,out)
                    if tmp.stat().st_size!=f['bytes'] or sha256(tmp)!=f['sha256']:raise ValueError('Downloaded file checksum mismatch')
                    tmp.replace(p);break
                except Exception:
                    if attempt==2:raise
                    time.sleep(attempt+1)
        if p.stat().st_size!=f['bytes'] or sha256(p)!=f['sha256']:raise ValueError(f'Pinned file mismatch: {p}; use a separate clean cache')
        return dict(path=f['path'],sha256=f['sha256'],bytes=f['bytes'])
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:manifest=list(pool.map(fetch,needed))
    return manifest


def score_fingerprint(table):
    ordered=table.sort_values(['game_pk','play_id'])
    canonical='\n'.join(f'{int(r.game_pk)}:{r.play_id}:{r.anomaly_score:.6f}' for r in ordered.itertuples())
    return hashlib.sha256(canonical.encode()).hexdigest()


def run_pipeline(config_path,data_root,run_root,mode,run_name,download=False):
    start=time.monotonic();config_path=Path(config_path);config=json.loads(config_path.read_text())
    if config['k']!=50 or config['metric']!='manhattan' or config['features']!=FEATURES:
        raise ValueError('This notebook executes only the frozen full14 Manhattan k=50 configuration')
    games=selected_games(config,mode);test=set(g['game_pk'] for g in config['games'] if g['split']=='test')
    source=acquire_inputs(config,data_root,games,download=download)
    out,models=reserve_run_paths(run_root,run_name)
    info=pd.read_csv(Path(data_root)/f"{config['season']}/pbp_info.csv.gz",low_memory=False)
    meta=info[info.game_pk.isin(games.game_pk)&info.game_type.eq('R')].copy()
    keys=['game_pk','play_id']
    if meta.duplicated(keys).any():raise ValueError('Duplicate metadata pitch keys')
    table=meta.merge(games,on='game_pk',validate='many_to_one')
    lookup=table.set_index(keys).index;rows=[];statuses=[]
    for game in games.game_pk:
        if game in test:raise ValueError('Final test read forbidden')
        raw=pd.read_csv(Path(data_root)/f"{config['season']}/glove_locations/{game}.csv.gz")
        if not raw.game_pk.eq(game).all():raise ValueError('Tracking file has wrong game identity')
        for pid,g in raw.groupby('play_id',sort=False):
            if (game,pid) not in lookup:raise ValueError('Tracking pitch missing from selected metadata')
            try:features=summarize_pitch(g);status='eligible';reason=''
            except ValueError as error:features={'feature_failure':str(error)};status='excluded';reason=str(error)
            statuses.append(dict(game_pk=int(game),play_id=pid,feature_status=status,exclusion_reason=reason))
            rows.append({'game_pk':int(game),'play_id':pid,**features})
    table=table.merge(pd.DataFrame(statuses,columns=keys+['feature_status','exclusion_reason']),on=keys,how='left',validate='one_to_one')
    table['feature_status']=table.feature_status.fillna('missing_trajectory');table['exclusion_reason']=table.exclusion_reason.fillna('missing_trajectory')
    full=attach_feature_rows(table,rows).sort_values(keys).reset_index(drop=True)
    state=fit_preprocessor(full);scaled={}
    for role in ['train','validation']:
        eligible=full[full.split.eq(role)&full.feature_status.eq('eligible')]
        scaled[role]=eligible[keys+['split']].reset_index(drop=True).join(pd.DataFrame(transform(eligible,state),columns=FEATURES))
    allsplits=pd.DataFrame(config['games'])
    validate_development_inputs(scaled['train'],scaled['validation'],allsplits,state)
    t=time.monotonic();model=fit_lof(scaled['train'][FEATURES],50,'manhattan');fit_s=time.monotonic()-t
    t=time.monotonic();v=scaled['validation'];ranked=v[keys].copy();ranked['anomaly_score']=novelty_scores(model,v[FEATURES]);score_s=time.monotonic()-t
    ranked=ranked.sort_values(['anomaly_score','game_pk','play_id'],ascending=[False,True,True]);ranked['rank']=np.arange(1,len(ranked)+1)
    coverage=full[full.split.eq('validation')].merge(ranked,on=keys,how='left',validate='one_to_one')
    fingerprint=score_fingerprint(ranked);expected=config['expected_reproduction'];matches=None
    if mode=='reproduce':
        matches=(len(scaled['train'])==expected['training_eligible'] and len(v)==expected['validation_eligible'] and len(coverage)==expected['validation_metadata'] and fingerprint==expected['validation_score_fingerprint_6dp'])
        if not matches:raise RuntimeError('Development reproduction differs from the frozen baseline. Investigate versions/data; do not tune on final test.')
    bundle={'model':model,'preprocessor':state,'features':FEATURES,'model_id':config['model_id'],'mode':mode}
    joblib.dump(bundle,models/'selected-lof.joblib')
    reloaded=joblib.load(models/'selected-lof.joblib')
    np.testing.assert_allclose(novelty_scores(reloaded['model'],v[FEATURES]),novelty_scores(model,v[FEATURES]),rtol=1e-12,atol=1e-12)
    (models/'preprocessor.json').write_text(json.dumps(state,indent=2,allow_nan=False))
    full.to_csv(out/'pitch-features.csv.gz',index=False);ranked.to_csv(out/'validation-ranked.csv',index=False);coverage.to_csv(out/'validation-coverage.csv.gz',index=False)
    games.to_csv(out/'game-splits-used.csv',index=False)
    for role,data in scaled.items():data.to_csv(out/f'{role}-scaled.csv.gz',index=False)
    code_hashes={p.name:sha256(p) for p in Path(__file__).parent.glob('*.py')}
    summary={'mode':mode,'run_name':run_name,'model_id':config['model_id'],'feature_version':FEATURE_VERSION,
             'training_games':int(games[games.split.eq('train')].game_pk.nunique()),'validation_games':int(games[games.split.eq('validation')].game_pk.nunique()),
             'training_eligible':len(scaled['train']),'validation_eligible':len(v),'validation_metadata':len(coverage),
             'validation_coverage_fraction':len(v)/len(coverage),'validation_status_counts':coverage.feature_status.value_counts().to_dict(),
             'fit_s':fit_s,'score_s':score_s,'elapsed_s':time.monotonic()-start,
             'process_peak_rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2 if sys.platform=='darwin' else 1024),
             'baseline_reproduction_matches':matches,'validation_score_fingerprint_6dp':fingerprint,
             'test_scored':False,'test_trajectory_reads':0,'threshold':None,'dataset_revision':config['dataset_revision'],
             'config_sha256':sha256(config_path),'code_hashes':code_hashes,'verified_source_files':source,
             'versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'sklearn':sklearn.__version__},
             'interpretation':'Smoke uses a smaller training reference and is not the reviewed baseline. Scores represent unusualness, not decoy probability.'}
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    return dict(summary=summary,out=out,models=models,ranked=ranked,coverage=coverage,games=games,feature_table=full)
