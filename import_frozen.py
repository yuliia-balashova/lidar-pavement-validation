"""Adapt an author-supplied R6 frozen dataset without recomputing observations."""
from pathlib import Path
import json
import shutil
import numpy as np
from io_utils import read_csv, sha256
from prepare import seal


def import_r6(source, destination):
    source,root=Path(source).resolve(),Path(destination).resolve()
    inputs=source/'inputs';d=read_csv(inputs/'dataset_R5.csv')
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir()
    # Retain local geometry, targets and features; never export absolute coordinates.
    d=d.drop(columns=['X_center','Y_center'],errors='ignore')
    d.to_csv(root/'inputs/windows.csv',index=False,float_format='%.17g')
    for name in ('feature_schema.json','geometry_config.json'):
        shutil.copyfile(inputs/name,root/'inputs'/name)
    for b in (128,512):shutil.copyfile(inputs/f'points_{b}_R5.npz',root/f'inputs/points_{b}.npz')
    for name in ('profiles_all.npz','source_core_indices.npz'):
        a=np.load(inputs/name,allow_pickle=False);lookup={str(v):i for i,v in enumerate(a['patch_id'])}
        ix=np.array([lookup[v] for v in d.patch_id],dtype=int)
        if 'offsets' in a:
            offsets,point_ids=a['offsets'],a['source_point_id']
            chunks=[point_ids[offsets[i]:offsets[i+1]] for i in ix]
            np.savez_compressed(root/'inputs'/name,patch_id=d.patch_id.to_numpy(dtype=str),
                                section=d.section.to_numpy(dtype=str),offsets=np.cumsum([0]+[len(v) for v in chunks]),
                                source_point_id=np.concatenate(chunks))
        else:
            np.savez_compressed(root/'inputs'/name,**{k:a[k][ix] for k in a.files})
    sources=json.loads((inputs/'sources.json').read_text())
    import pandas as pd
    pd.DataFrame([dict(section=str(s['section']),s_min=s['s_start'],s_max=s['s_last_start']+2)
                  for s in sources if str(s['section']) in set(d.section)]).to_csv(root/'inputs/section_extents.csv',index=False,float_format='%.17g')
    config=json.loads((source/'config.json').read_text())
    config['minimum_inner_validation_windows']=10;config['minimum_inner_fit_windows']=100
    (root/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    shutil.copyfile(source/'results/splits.json',root/'splits.json')
    (root/'IMPORT_PROVENANCE.json').write_text(json.dumps(dict(adapter='R6 frozen inputs',
        original_matrix_sha256=sha256(inputs/'dataset_R5.csv'), original_splits_sha256=sha256(source/'results/splits.json'),
        rows=len(d),absolute_coordinates_removed=True,models_or_targets_reestimated=False),indent=2)+'\n')
    seal(root)
    return root
