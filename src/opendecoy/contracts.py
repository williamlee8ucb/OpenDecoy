"""Explicit development-input contracts, active even under python -O."""
import hashlib
import numpy as np
from .features import FEATURES
from .preprocessing import validate_state


def validate_development_inputs(train, validation, splits, state):
    required = {'game_pk', 'split'}
    if not required <= set(splits.columns) or splits[list(required)].isna().any().any():
        raise ValueError('Invalid split manifest')
    if splits.game_pk.duplicated().any() or set(splits.split) != {'train', 'validation', 'test'}:
        raise ValueError('Games must have one valid split assignment')
    validate_state(state)
    for role, table in [('train', train), ('validation', validation)]:
        if list(table.columns) != ['game_pk', 'play_id', 'split'] + FEATURES:
            raise ValueError('Unexpected scaled feature schema/order: ' + role)
        if table.empty or table[['game_pk','play_id','split']].isna().any().any():
            raise ValueError('Empty or unidentified pitch table: ' + role)
        if table.play_id.astype(str).str.strip().eq('').any() or table.duplicated(['game_pk','play_id']).any():
            raise ValueError('Missing or duplicate pitch keys: ' + role)
        assigned = set(splits[splits.split.eq(role)].game_pk)
        if not table.split.eq(role).all() or not set(table.game_pk) <= assigned:
            raise ValueError('Pitch assigned to wrong or unknown game split: ' + role)
        if not np.isfinite(table[FEATURES].to_numpy(dtype=float)).all():
            raise ValueError('Nonfinite scaled features: ' + role)
    keys = sorted(f'{a}:{b}' for a,b in train[['game_pk','play_id']].itertuples(index=False,name=None))
    digest = hashlib.sha256('\n'.join(keys).encode()).hexdigest()
    if (state.get('fit_rows') != len(train) or state.get('fit_pitch_keys_sha256') != digest
            or set(state.get('fit_game_ids', [])) != set(train.game_pk)):
        raise ValueError('Preprocessing state belongs to a different training cohort')


def reserve_run_paths(root, name):
    """Never overwrite a frozen run or allow a run name to escape its directory."""
    import re
    from pathlib import Path
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,63}', name):
        raise ValueError('Run name must be a simple directory name')
    root = Path(root)
    out, models = root/'outputs'/name, root/'models'/name
    if out.exists() or models.exists():
        raise FileExistsError('Run already exists; choose a new --run-name')
    out.mkdir(parents=True, exist_ok=False)
    models.mkdir(parents=True, exist_ok=False)
    return out, models
