"""Retrospective XGBoost analysis of the original 762-row table, not raw-LiDAR validation.

Only LOSO is available: original point identities and raw arrays are not inferred.
The supplied table is confidential and must not be committed to a public repository.
"""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys
import numpy as np
import pandas as pd
from io_utils import read_csv, sha256
from spatial_splits import _inner

SOFT = Path(__file__).resolve().parent
FEATURES = ['RMSz','IQRz','MADz','Ss','Sn','kappa1','kappa2','As','density','planarity']
TARGETS = ['Dmean','RD','RA','RW']


def prepare(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new output directory; an archival analysis is never overwritten.')
    original = read_csv(source, dtype={'segment':str})
    required = ['segment','s_center','lane_offset','RMS','IQR','MAD','Ss','Sn',
                'kappa1','kappa2','asym','density','planarity'] + [x+'_final' for x in TARGETS]
    if not set(required).issubset(original):
        raise ValueError('Missing archival columns: '+str(sorted(set(required)-set(original))))
    if len(original) != 762 or original.segment.nunique() != 8:
        raise ValueError('This audit requires the recovered 762-row, eight-section table.')
    if original[required].isna().any().any() or original.duplicated().any():
        raise ValueError('Missing values or duplicated archival rows.')
    d = original.rename(columns={'segment':'section','lane_offset':'n_center',
                                 'RMS':'RMSz','IQR':'IQRz','MAD':'MADz','asym':'As'}).copy()
    for name in TARGETS:
        d[name] = original[name+'_final']
    d['patch_id'] = [f'archive_{i:04d}' for i in range(len(d))]
    d = d[['patch_id','section','s_center','n_center']+FEATURES+TARGETS]
    if not np.isfinite(d[FEATURES+TARGETS+['s_center','n_center']].to_numpy(float)).all():
        raise ValueError('Non-finite numeric input.')
    cfg = json.loads((SOFT/'config.json').read_text())
    cfg['stage'] = 'retrospective tabular sensitivity; not raw point validation'
    sec = d.section.to_numpy(str); ix = np.arange(len(d)); folds = []
    for order, section in enumerate(sorted(set(sec))):
        tr, te = ix[sec != section], ix[sec == section]
        val = _inner(tr, sec, order, 10, 100)
        folds.append(dict(split_id='LOSO_'+section,scheme='LOSO',fold=section,buffer_m=None,
                          train=tr.tolist(),test=te.tolist(),inner_section=val,
                          inner_fit=tr[sec[tr] != val].tolist(),
                          inner_validation=tr[sec[tr] == val].tolist()))
    dataset = output/'dataset'; (dataset/'inputs').mkdir(parents=True)
    d.to_csv(dataset/'inputs/windows.csv',index=False,float_format='%.17g')
    (dataset/'inputs/feature_schema.json').write_text(json.dumps(dict(model_features=FEATURES,targets=TARGETS),indent=2)+'\n')
    (dataset/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (dataset/'splits.json').write_text(json.dumps(folds,indent=2)+'\n')
    names = ['config.json','splits.json','inputs/windows.csv','inputs/feature_schema.json']
    manifest = dict(scope='archival sensitivity fixed before training',
                    original_csv_sha256=sha256(source),
                    sha256={name:sha256(dataset/name) for name in names})
    (dataset/'PROTOCOL_FREEZE.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (output/'SCOPE.txt').write_text('Retrospective tabular LOSO sensitivity. This does not reproduce the original fitted models, validate raw geometry or isolate the effect of cohort size. No random/blocked overlap audit is possible from this table alone.\n')
    return dataset


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--csv',required=True); p.add_argument('--output',required=True)
    p.add_argument('--prepare-only',action='store_true'); args=p.parse_args()
    dataset=prepare(args.csv,args.output)
    if args.prepare_only:
        print(dataset); return
    out=Path(args.output).resolve(); env=os.environ.copy()
    env.update(LPV_DATASET_ROOT=str(dataset),LPV_OUTPUT_ROOT=str(out/'trained'))
    subprocess.run([sys.executable,str(SOFT/'engine/train_xgboost.py')],check=True,env=env)
    from evaluate import evaluate
    print(evaluate([out/'trained/xgboost/predictions.csv'],out/'metrics').to_string())


if __name__=='__main__':
    main()
