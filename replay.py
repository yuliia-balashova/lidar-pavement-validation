"""Reload fitted states and independently reproduce every exported prediction."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import pandas as pd
from io_utils import read_csv, sha256
from protocol_config import validate_architecture


def replay(dataset, output, models_root=None, tolerance=1e-7):
    root = Path(dataset).resolve()
    models = Path(models_root).resolve() if models_root else root
    out = Path(output).resolve()
    if not np.isfinite(tolerance) or tolerance < 0:
        raise ValueError('Tolerance must be finite and nonnegative.')
    for name,digest in json.loads((root/'PROTOCOL_FREEZE.json').read_text())['sha256'].items():
        if sha256(root/name)!=digest:raise ValueError('Dataset integrity check failed: '+name)
    manifest_path = models/'REPLAY_MANIFEST.json'
    if manifest_path.exists():
        meta = json.loads(manifest_path.read_text())
        if meta['dataset_protocol_sha256']!=sha256(root/'PROTOCOL_FREEZE.json'):
            raise ValueError('Saved models belong to a different dataset or split protocol.')
        for name,digest in meta['sha256'].items():
            if sha256(models/name)!=digest:raise ValueError('Saved model/export integrity failed: '+name)
    out.mkdir(parents=True, exist_ok=False)
    os.environ['LPV_DATASET_ROOT'],os.environ['LPV_OUTPUT_ROOT']=str(root),str(out)
    sys.path.insert(0,str(Path(__file__).parent/'engine'))
    from network_numpy import Network, grouped_inputs
    from validate import validate
    validate(root)
    d = read_csv(root/'inputs/windows.csv')
    schema = json.loads((root/'inputs/feature_schema.json').read_text())
    features,targets=schema['model_features'],schema['targets']
    X=d[features].to_numpy('float32'); XX=d[features].to_numpy(float); Y=d[targets].to_numpy(float)
    folds={f['split_id']:f for f in json.loads((root/'splits.json').read_text())}
    catalogue=json.loads((models/'model_catalog.json').read_text())
    expected=read_csv(models/'expected_predictions.csv',low_memory=False)
    keys=['model','point_budget','seed','split_id','patch_id']
    if expected[keys].isna().any().any() or expected.duplicated(keys).any():
        raise ValueError('Duplicate or incomplete expected identities.')
    catalogue_keys=[(c['model'],int(c['budget']),int(c['seed']),c['split_id']) for c in catalogue]
    if len(set(catalogue_keys))!=len(catalogue_keys):raise ValueError('Duplicate catalogue entries.')
    cfg=json.loads((root/'config.json').read_text())['neural']
    validate_architecture(cfg)
    groups={}
    for b in sorted({c['budget'] for c in catalogue if c['kind']=='neural'}):
        a=np.load(root/f'inputs/points_{b}.npz',allow_pickle=False)
        if not np.array_equal(a['patch_id'],d.patch_id):raise ValueError('Point row order mismatch.')
        groups[b]=grouped_inputs(a['points'],cfg['groups'],cfg['neighbors'],cfg['radius_m'])[:2]
    checks=[]; predictions=[]; consumed=set()

    def compare(model,budget,seed,split,pred):
        f=folds[split];te=np.array(f['test'],dtype=int)
        e=expected[(expected.split_id==split)&(expected.model==model)&
                   (expected.point_budget==budget)&(expected.seed==seed)]
        if len(e)!=len(te) or set(e.patch_id)!=set(d.iloc[te].patch_id):
            raise ValueError('Expected predictions do not match the complete test fold: '+split+' '+model)
        consumed.update(e.index.tolist())
        e=e.set_index('patch_id').loc[d.iloc[te].patch_id]
        np.testing.assert_allclose(e[[t+'_true' for t in targets]].to_numpy(),Y[te],rtol=0,atol=1e-12)
        ep=e[[t+'_pred' for t in targets]].to_numpy()
        if not np.array_equal(np.isfinite(pred),np.isfinite(ep)):
            raise AssertionError('Prediction availability changed: '+split+' '+model)
        valid=np.isfinite(pred)
        error=float(np.max(abs(pred[valid]-ep[valid]))) if valid.any() else 0.
        if error>tolerance:raise AssertionError((split,model,error,tolerance))
        checks.append(dict(model=model,budget=budget,seed=seed,split_id=split,n=len(te),
                           max_absolute_prediction_difference=error))
        frame=d.iloc[te][['patch_id','section']].reset_index(drop=True).copy()
        frame['model']=model;frame['point_budget']=budget;frame['seed']=seed
        frame['split_id']=split;frame['scheme']=f['scheme'];frame['fold']=f['fold']
        for j,t in enumerate(targets):frame[t+'_true']=Y[te,j];frame[t+'_pred']=pred[:,j]
        frame['valid_prediction']=np.isfinite(pred).all(1);predictions.append(frame)

    for count,c in enumerate(catalogue):
        te=np.array(folds[c['split_id']]['test'],dtype=int);path=(models/c['path']).resolve()
        if not path.is_relative_to(models):raise ValueError('Model path escapes models root.')
        if c['kind']=='neural':
            s=np.load(path/'scalers.npz',allow_pickle=False)
            model=Network(c['model']=='Hybrid',c['seed']);model.load(path/'weights.npz')
            v,centres=groups[c['budget']]
            pred=model.predict(v[te],centres[te],((X[te]-s['x_mean'])/s['x_scale']).astype('float32'))*s['y_scale']+s['y_mean']
        elif c['kind']=='xgboost':
            import xgboost as xgb
            s=np.load(path/'scalers.npz',allow_pickle=False)
            x=((X[te]-s['x_mean'])/s['x_scale']).astype('float32')
            pred=np.empty((len(te),len(targets)));dm=xgb.DMatrix(x,feature_names=features,nthread=2)
            for j,t in enumerate(targets):
                model=xgb.Booster(params={'nthread':2});model.load_model(path/(t+'.json'));model.set_param({'nthread':2})
                pred[:,j]=model.predict(dm)*s['y_scale'][j]+s['y_mean'][j]
        elif c['kind']=='ridge':
            s=np.load(path,allow_pickle=False)
            pred=(((XX[te]-s['x_mean'])/s['x_scale'])@s['coef'].T+s['intercept'])*s['y_scale']+s['y_mean']
        else:raise ValueError('Unknown saved model kind: '+c['kind'])
        compare(c['model'],c['budget'],c['seed'],c['split_id'],pred)
        if (count+1)%25==0:print('Replayed',count+1,'of',len(catalogue),flush=True)
    direct=None
    remaining=expected.loc[~expected.index.isin(consumed)]
    for (model,budget,seed,split),e in remaining.groupby(['model','point_budget','seed','split_id']):
        f=folds[split];tr=np.array(f['train'],dtype=int);te=np.array(f['test'],dtype=int)
        if model in ('TrainingMean','TrainingMedian'):
            value=Y[tr].mean(0) if model=='TrainingMean' else np.median(Y[tr],axis=0)
            pred=np.broadcast_to(value,(len(te),len(targets)))
        elif model in ('DirectGeometryFull','DirectGeometrySampled'):
            if direct is None:
                from baselines import references
                direct=references(d,targets)
            pred=direct[(model,int(budget))][te]
        else:raise ValueError('Expected model has no fitted state: '+model)
        compare(model,int(budget),int(seed),split,pred)
    if len(consumed)!=len(expected):raise ValueError('Some expected rows were not checked.')
    pd.DataFrame(checks).to_csv(out/'replay_checks.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'replayed_predictions.csv',index=False,float_format='%.17g')
    report=dict(model_entries_replayed=len(catalogue),neural_fits=sum(c['kind']=='neural' for c in catalogue),
                xgboost_folds=sum(c['kind']=='xgboost' for c in catalogue),ridge_folds=sum(c['kind']=='ridge' for c in catalogue),
                prediction_groups_checked=len(checks),prediction_rows_checked=len(consumed),
                maximum_absolute_prediction_difference=max(c['max_absolute_prediction_difference'] for c in checks),
                tolerance=tolerance,new_training=False,export_manifest_verified=manifest_path.exists())
    (out/'REPLAY_REPORT.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True);return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--dataset',required=True);p.add_argument('--output',required=True)
    p.add_argument('--models-root');a=p.parse_args();replay(a.dataset,a.output,a.models_root)
