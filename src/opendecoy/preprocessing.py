"""Serializable train-only median imputation and population-standard scaling."""
import hashlib
import numpy as np
from .features import FEATURES, FEATURE_VERSION


OPTIONAL_FEATURES = {'late_dx_in', 'late_dz_in'}


def measured_matrix(table):
    if 'feature_status' in table and not table.feature_status.eq('eligible').all():
        raise ValueError('Only eligible trajectories may be preprocessed')
    x = table[FEATURES].to_numpy(dtype=float, copy=True)
    required = [i for i, f in enumerate(FEATURES) if f not in OPTIONAL_FEATURES]
    if not np.isfinite(x[:, required]).all():
        raise ValueError('Missing/nonfinite measured trajectory features; cannot impute a missing trajectory')
    return x


def validate_state(state):
    if state.get('features') != FEATURES or state.get('feature_version') != FEATURE_VERSION:
        raise ValueError('Feature schema/version mismatch')
    for name in ['impute_median', 'mean', 'scale']:
        a = np.asarray(state.get(name), dtype=float)
        if a.shape != (len(FEATURES),) or not np.isfinite(a).all():
            raise ValueError('Invalid preprocessing state: ' + name)
        if name == 'scale' and (a <= 0).any():
            raise ValueError('Preprocessing scales must be positive')


def fit_preprocessor(table):
    """Accept a complete pitch table, but select training/eligible rows internally."""
    train=table[table.split.eq('train') & table.feature_status.eq('eligible')]
    if train.empty: raise ValueError('No eligible training pitches')
    x=measured_matrix(train)
    x[~np.isfinite(x)]=np.nan
    if np.isnan(x).all(axis=0).any(): raise ValueError('All-missing training feature')
    median=np.nanmedian(x,axis=0); filled=np.where(np.isnan(x),median,x)
    mean=filled.mean(axis=0); scale=filled.std(axis=0,ddof=0)
    constant=scale<=np.finfo(float).eps
    scale[constant]=1.
    keys=sorted(f'{a}:{b}' for a,b in train[['game_pk','play_id']].itertuples(index=False,name=None))
    return {'feature_version':FEATURE_VERSION,'features':FEATURES,
            'impute_median':median.tolist(),'mean':mean.tolist(),'scale':scale.tolist(),
            'constant_features':[f for f,c in zip(FEATURES,constant) if c],
            'fit_rows':len(train),'fit_game_ids':sorted(map(int,train.game_pk.unique())),
            'fit_pitch_keys_sha256':hashlib.sha256('\n'.join(keys).encode()).hexdigest(),
            'method':'train medians; train population mean/std (ddof=0); constant scale=1'}


def transform(table,state):
    validate_state(state)
    x=measured_matrix(table)
    x=np.where(np.isfinite(x),x,np.array(state['impute_median']))
    result=(x-np.array(state['mean']))/np.array(state['scale'])
    if not np.isfinite(result).all(): raise ValueError('Nonfinite transformed features')
    return result
