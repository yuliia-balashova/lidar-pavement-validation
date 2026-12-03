"""Dataset and split checks remain active under python -O."""
from pathlib import Path
from io_utils import read_csv
import json
import numpy as np, pandas as pd

def validate(root):
    root = Path(root)
    d = read_csv(root / 'inputs/windows.csv')
    s = json.loads((root / 'inputs/feature_schema.json').read_text())
    if d.patch_id.isna().any() or d.patch_id.duplicated().any() or d.section.isna().any():
        raise ValueError('Invalid row identities.')
    if not np.isfinite(d[s['model_features'] + s['targets']].to_numpy(float)).all():
        raise ValueError('Non-finite model data.')
    if not (len(s['model_features']) == 10 and len(s['targets']) == 4):
        raise ValueError("Dataset validation failed: len(s['model_features']) == 10 and len(s['targets']) == 4")
    if not ((d[s['targets']].to_numpy() >= 0).all() and np.allclose(d.Dmean, d.RA / d.RW, atol=1e-10, rtol=1e-08)):
        raise ValueError("Dataset validation failed: (d[s['targets']].to_numpy() >= 0).all() and np.allclose(d.Dmean, d.RA / d.RW, atol=1e-10, rtol=1e-08)")
    for b in [128, 512]:
        a = np.load(root / f'inputs/points_{b}.npz', allow_pickle=False)
        if not (a['points'].shape == (len(d), b, 3) and np.isfinite(a['points']).all() and np.array_equal(a['patch_id'], d.patch_id)):
            raise ValueError("Dataset validation failed: a['points'].shape == (len(d), b, 3) and np.isfinite(a['points']).all() and np.array_equal(a['patch_id'], d.patch_id)")
    p = np.load(root / 'inputs/source_core_indices.npz', allow_pickle=False)
    off = p['offsets']
    point_ids = p['source_point_id']
    if not np.array_equal(p['patch_id'], d.patch_id):
        raise ValueError("Dataset validation failed: np.array_equal(p['patch_id'], d.patch_id)")
    if not (len(off) == len(d) + 1 and off[0] == 0 and (off[-1] == len(point_ids)) and (np.diff(off) > 0).all()):
        raise ValueError('Dataset validation failed: len(off) == len(d) + 1 and off[0] == 0 and (off[-1] == len(point_ids)) and (np.diff(off) > 0).all()')
    sec = d.section.astype(str).to_numpy()
    folds = json.loads((root / 'splits.json').read_text())
    audits = []
    if not folds or len({f['split_id'] for f in folds}) != len(folds):
        raise ValueError('Missing or duplicate split IDs.')
    if 'section' in p and (not np.array_equal(p['section'], sec)):
        raise ValueError('Provenance section order mismatch.')
    for i in range(len(d)):
        ids = point_ids[off[i]:off[i + 1]]
        if len(np.unique(ids)) != len(ids):
            raise ValueError('Duplicate source observation within a window.')
    for f in folds:
        tr, te, fit, va = [np.array(f[k], dtype=int) for k in ['train', 'test', 'inner_fit', 'inner_validation']]
        for a in [tr, te, fit, va]:
            if not (len(a) > 0 and len(set(a)) == len(a) and (a.min() >= 0) and (a.max() < len(d))):
                raise ValueError('Dataset validation failed: len(a) > 0 and len(set(a)) == len(a) and (a.min() >= 0) and (a.max() < len(d))')
        if not (not set(tr) & set(te) and set(fit) | set(va) == set(tr) and (not set(fit) & set(va))):
            raise ValueError('Dataset validation failed: not set(tr) & set(te) and set(fit) | set(va) == set(tr) and (not set(fit) & set(va))')
        if not not set(sec[fit]) & set(sec[va]):
            raise ValueError('Dataset validation failed: not set(sec[fit]) & set(sec[va])')
        if f['scheme'] == 'LOSO':
            if not not set(sec[tr]) & set(sec[te]):
                raise ValueError('Dataset validation failed: not set(sec[tr]) & set(sec[te])')
        train_ids = {c: np.unique(np.concatenate([point_ids[off[i]:off[i + 1]] for i in tr if sec[i] == c])) for c in set(sec[tr])}
        shared = sum((int(np.isin(point_ids[off[i]:off[i + 1]], train_ids[sec[i]]).sum()) for i in te if sec[i] in train_ids))
        if f['scheme'] != 'Random':
            if not shared == 0:
                raise ValueError(('source overlap', f['split_id']))
        if f.get('buffer_m') is not None:
            for i in te:
                a = tr[sec[tr] == sec[i]]
                if len(a):
                    if not np.min(abs(d.s_center.to_numpy()[a] - d.s_center.iloc[i]) - 2) >= f['buffer_m'] - 1e-09:
                        raise ValueError("Dataset validation failed: np.min(abs(d.s_center.to_numpy()[a] - d.s_center.iloc[i]) - 2) >= f['buffer_m'] - 1e-09")
        audits.append({'split_id': f['split_id'], 'scheme': f['scheme'], 'shared_test_point_occurrences': int(shared)})
    return audits
