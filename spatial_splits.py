"""Generate the six evaluation designs used in the study and audit shared observations.

Designs: repeated random window splits, within-section longitudinal blocks with
edge-to-edge buffers, and leave-one-section-out (LOSO). For every outer split one
complete training section is reserved for inner validation (model selection).
Shared observations are counted from the persistent source-point identifiers of
each window, so overlap is measured directly rather than inferred from geometry.
"""
from pathlib import Path
from io_utils import read_csv
import json
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split


def _inner(tr, sec, order, minimum_validation=10, minimum_fit=100):
    secs = sorted(set(sec[tr]))
    cand = secs[order % len(secs):] + secs[:order % len(secs)]
    for c in cand:
        if np.sum(sec[tr] == c) >= minimum_validation and np.sum(sec[tr] != c) >= minimum_fit:
            return c
    raise ValueError('No admissible inner-validation section.')


def create(root, designs=('loso', 'random', 'blocked'), random_seeds=(11, 23, 37, 42, 101),
           test_fraction=0.2, blocks=5, buffers=(0, 2, 5, 10), window_length=2.0,
           infer_section_extents=False):
    root = Path(root)
    cfg = json.loads((root / 'config.json').read_text())
    if not designs or len(set(designs)) != len(designs) or set(designs) - {'loso','random','blocked'}:
        raise ValueError('Specify distinct known designs.')
    if blocks < 2 or not 0 < test_fraction < 1 or window_length <= 0:
        raise ValueError('Invalid block count, test fraction or window length.')
    if len(set(random_seeds)) != len(random_seeds):
        raise ValueError('Random seeds must be unique.')
    if not buffers or any(not np.isfinite(g) or g < 0 for g in buffers) or len(set(buffers)) != len(buffers):
        raise ValueError('Buffers must be finite, nonnegative and unique.')
    d = read_csv(root / 'inputs/windows.csv', dtype={'section': str})
    sec = d.section.astype(str).to_numpy(); s = d.s_center.to_numpy(); n = d.n_center.to_numpy()
    ix = np.arange(len(d)); folds = []
    if 'loso' in designs:
        for c in sorted(set(sec)):
            folds.append(dict(scheme='LOSO', fold=c, buffer_m=None, train=ix[sec != c], test=ix[sec == c]))
    if 'random' in designs:
        for seed in random_seeds:
            tr, te = train_test_split(ix, test_size=test_fraction, random_state=seed)
            folds.append(dict(scheme='Random', fold=str(seed), buffer_m=None, train=np.sort(tr), test=np.sort(te)))
    if 'blocked' in designs:
        extent_path = root / 'inputs/section_extents.csv'
        if extent_path.exists():
            extent = read_csv(extent_path)
            if not {'section','s_min','s_max'}.issubset(extent) or extent.section.duplicated().any():
                raise ValueError('section_extents.csv requires one section,s_min,s_max row per section.')
            extent = extent.set_index('section')
        elif not infer_section_extents:
            raise ValueError('Blocked evaluation requires inputs/section_extents.csv with original crop bounds. '
                             'For new-data exploration only, opt in with --infer-section-extents.')
        else:
            extent = None
        block = np.zeros(len(d), int)
        for c in set(sec):
            m = sec == c
            if extent is None:
                lo, hi = s[m].min() - window_length / 2, s[m].max() + window_length / 2
            else:
                if c not in extent.index:
                    raise ValueError('Missing section extent: ' + c)
                lo, hi = float(extent.loc[c,'s_min']), float(extent.loc[c,'s_max'])
            if not np.isfinite([lo,hi]).all() or hi <= lo or (s[m] < lo).any() or (s[m] > hi).any():
                raise ValueError('Invalid section extent: ' + c)
            block[m] = np.clip(((s[m] - lo) / (hi - lo) * blocks).astype(int), 0, blocks - 1)
        for gap in buffers:
            for k in range(blocks):
                te = ix[block == k]; tr = ix[block != k]; keep = np.ones(len(tr), bool)
                for c in set(sec[te]):
                    pos = np.flatnonzero(sec[tr] == c); tests = s[te[sec[te] == c]]
                    if len(pos):
                        keep[pos] = np.min(np.abs(s[tr[pos], None] - tests[None, :]) - window_length, axis=1) >= gap - 1e-9
                label = f'{int(gap):02d}' if float(gap).is_integer() else repr(float(gap)).replace('.', 'p')
                folds.append(dict(scheme=f'Blocked_b{label}', fold=str(k), buffer_m=float(gap), train=tr[keep], test=te,
                                  extent_source='inferred_retained_windows' if extent is None else 'explicit_crop_bounds'))
    prov = np.load(root / 'inputs/source_core_indices.npz', allow_pickle=False)
    if not np.array_equal(prov['patch_id'], d.patch_id.to_numpy(dtype=str)):
        raise ValueError('Point provenance and window row order differ.')
    off = prov['offsets']; pts = prov['source_point_id']
    raw = [pts[off[i]:off[i + 1]] for i in range(len(d))]
    audit = []
    for order, f in enumerate(folds):
        tr, te = f['train'], f['test']
        if len(tr) < 4 or len(te) == 0:
            raise ValueError(f"Split {f['scheme']}_{f['fold']} has insufficient support.")
        val = _inner(tr, sec, order, cfg.get('minimum_inner_validation_windows',10),
                     cfg.get('minimum_inner_fit_windows',100))
        f.update(split_id=f"{f['scheme']}_{f['fold']}", inner_section=val,
                 inner_fit=tr[sec[tr] != val], inner_validation=tr[sec[tr] == val])
        trainraw = {c: np.unique(np.concatenate([raw[i] for i in tr[sec[tr] == c]])) for c in set(sec[tr])}
        shared = total = rect = 0; gap_min = np.inf
        for i in te:
            same = tr[sec[tr] == sec[i]]
            if len(same):
                g = np.abs(s[same] - s[i]) - window_length; gap_min = min(gap_min, float(g.min()))
                rect += bool(np.any((np.abs(s[same] - s[i]) < window_length - 1e-9) & (np.abs(n[same] - n[i]) < 4 - 1e-9)))
            shared += int(np.isin(raw[i], trainraw[sec[i]]).sum()) if sec[i] in trainraw else 0
            total += len(raw[i])
        audit.append(dict(split_id=f['split_id'], scheme=f['scheme'], fold=f['fold'], n_train=len(tr), n_test=len(te),
                          inner_validation_section=val, minimum_same_section_edge_gap_m=gap_min,
                          test_windows_with_rectangle_overlap=rect, shared_core_point_occurrences=shared,
                          core_point_occurrences_in_test=total, shared_source_point_fraction=shared / total))
    if len({f['split_id'] for f in folds}) != len(folds):
        raise ValueError('Duplicate split IDs; no files written.')
    (root / 'splits.json').write_text(json.dumps([{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in f.items()} for f in folds], indent=1) + '\n')
    a = pd.DataFrame(audit); a.to_csv(root / 'split_audit.csv', index=False)
    summary = a.groupby('scheme').apply(lambda g: pd.Series(dict(splits=len(g), min_train=g.n_train.min(), max_train=g.n_train.max(),
              shared_fraction=g.shared_core_point_occurrences.sum() / g.core_point_occurrences_in_test.sum())), include_groups=False)
    return summary
