"""Novelty-only scoring and common ranking diagnostics."""
import numpy as np
from scipy.stats import spearmanr
from sklearn.neighbors import LocalOutlierFactor
from .features import FEATURES

FEATURE_SETS={
    'full14':FEATURES,
    'compact11':[f for f in FEATURES if f not in ['mean_speed_in_s','max_speed_in_s','peak_speed_time_s']],
}


def fit_lof(x,k,metric):
    x=np.asarray(x,dtype=float)
    if x.ndim!=2 or not np.isfinite(x).all() or not 1<k<len(x):
        raise ValueError('Invalid training matrix or neighborhood size')
    return LocalOutlierFactor(n_neighbors=k,metric=metric,novelty=True,
                              contamination='auto',algorithm='ball_tree',n_jobs=1).fit(x)


def novelty_scores(model,x):
    """Call only with unseen pitches; higher is more unusual, not probability."""
    scores=-model.score_samples(x)
    if not np.isfinite(scores).all():raise ValueError('Nonfinite scores')
    return scores


def compare_rankings(a,b,k=100):
    a,b=np.asarray(a),np.asarray(b)
    if len(a)!=len(b) or len(a)<2:raise ValueError('Ranking inputs must align')
    k=min(k,len(a))
    # Stable ordering resolves exact ties by existing common pitch order.
    sa=set(np.argsort(-a,kind='stable')[:k]);sb=set(np.argsort(-b,kind='stable')[:k])
    return {'top100_overlap':len(sa&sb)/k,'spearman':float(spearmanr(a,b).statistic)}
