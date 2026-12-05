"""Deterministic pitch-level summaries; no learned parameters or interpolation."""
import numpy as np
import pandas as pd

FEATURE_VERSION = 'glove-summary-v1'
FEATURES = [
    'median_x_in', 'median_z_in', 'range_x_in', 'range_z_in',
    'net_dx_in', 'net_dz_in', 'observed_path_in',
    'mean_speed_in_s', 'p90_speed_in_s', 'max_speed_in_s',
    'stationary_time_fraction', 'peak_speed_time_s',
    'late_dx_in', 'late_dz_in',
]
# All constants fixed before this run; later changes require a new version.
WINDOW = (-2., -.3)
MAX_SPEED_GAP_S = .1
STATIONARY_SPEED_IN_S = 3.
LATE_WINDOW = (-.8, -.3)


def summarize_pitch(g):
    """Return model features and non-model coverage diagnostics, or fail explicitly.

    Call only for phase-2 eligible pitches. Paths/speeds omit gaps >0.1 s.
    Endpoint displacement describes observed endpoints, not inferred gap motion.
    """
    numeric=['frame_idx','fps','release_s','x_in','z_in','y_depth_ft']
    a=g[numeric].apply(pd.to_numeric,errors='coerce')
    if any(a[c].nunique(dropna=True)!=1 for c in ['fps','release_s','y_depth_ft']):
        raise ValueError('inconsistent_timing_or_depth')
    valid=np.isfinite(a).all(axis=1)&a.fps.gt(0)
    a=a[valid].sort_values('frame_idx')
    if a.frame_idx.duplicated().any(): raise ValueError('duplicate_frames')
    t=a.frame_idx.to_numpy()/a.fps.to_numpy()-a.release_s.to_numpy()
    mask=(t>=WINDOW[0]-1e-9)&(t<=WINDOW[1]+1e-9); a=a.loc[mask]; t=t[mask]
    if len(t)<10 or t[-1]-t[0]<1. or np.diff(t).max()>.25:
        raise ValueError('phase2_quality_mismatch')
    x=a.x_in.to_numpy(); z=a.z_in.to_numpy()
    dt=np.diff(t); ds=np.hypot(np.diff(x),np.diff(z))
    adjacent=(dt>0)&(dt<=MAX_SPEED_GAP_S)
    if not adjacent.any(): raise ValueError('no_adjacent_motion_segments')
    speed=ds[adjacent]/dt[adjacent]; dur=dt[adjacent]
    peak=np.flatnonzero(adjacent)[np.argmax(speed)]
    late=(t>=LATE_WINDOW[0]-1e-9)&(t<=LATE_WINDOW[1]+1e-9)
    late_ok=int(late.sum())>=2 and np.ptp(t[late])>=.3
    v={
        'median_x_in':np.median(x),'median_z_in':np.median(z),
        'range_x_in':np.ptp(x),'range_z_in':np.ptp(z),
        'net_dx_in':x[-1]-x[0],'net_dz_in':z[-1]-z[0],
        'observed_path_in':ds[adjacent].sum(),
        'mean_speed_in_s':ds[adjacent].sum()/dur.sum(),
        'p90_speed_in_s':np.quantile(speed,.9),'max_speed_in_s':speed.max(),
        'stationary_time_fraction':dur[speed<=STATIONARY_SPEED_IN_S].sum()/dur.sum(),
        'peak_speed_time_s':(t[peak]+t[peak+1])/2,
        'late_dx_in':x[late][-1]-x[late][0] if late_ok else np.nan,
        'late_dz_in':z[late][-1]-z[late][0] if late_ok else np.nan,
    }
    return {**v,'observed_duration_s':float(dur.sum()),
            'window_span_s':float(t[-1]-t[0]),'window_n':len(t),
            'late_available':bool(late_ok)}


DIAGNOSTICS = ['observed_duration_s', 'window_span_s', 'window_n', 'late_available']


def attach_feature_rows(table, rows):
    """Preserve every pitch; missing extraction must never become an imputed pitch."""
    columns = ['game_pk', 'play_id'] + FEATURES + DIAGNOSTICS + ['feature_failure']
    features = pd.DataFrame(rows).reindex(columns=columns)
    features['feature_record_present'] = True
    result = table.merge(features, on=['game_pk', 'play_id'], how='left', validate='one_to_one')
    missing = result.feature_status.eq('eligible') & result.feature_record_present.isna()
    failed = result.feature_failure.notna()
    result.loc[missing | failed, 'feature_status'] = 'excluded'
    result.loc[missing, 'exclusion_reason'] = 'missing_feature_record'
    result.loc[failed, 'exclusion_reason'] = result.loc[failed, 'feature_failure']
    result.loc[result.feature_status.ne('eligible'), FEATURES] = np.nan
    return result
