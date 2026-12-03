"""Dataset/output routing, data loading, scaling and prediction packing."""
from pathlib import Path
import os,json,hashlib,sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from io_utils import read_csv
import numpy as np,pandas as pd
HERE=Path(os.environ['LPV_DATASET_ROOT']).resolve()
R=Path(os.environ['LPV_OUTPUT_ROOT']).resolve();R.mkdir(parents=True,exist_ok=True)
def data():
    d=read_csv(HERE/'inputs/windows.csv');s=json.loads((HERE/'inputs/feature_schema.json').read_text())
    return d,d[s['model_features']].to_numpy('float32'),d[s['targets']].to_numpy('float32'),s['model_features'],s['targets']
def scale(a,ids):
    m=np.mean(a[ids].astype('float64'),axis=0);sd=np.std(a[ids].astype('float64'),axis=0);sd=np.where(sd>1e-12,sd,1)
    return m,sd
def pack(df,ids,pred,fold,model,budget=0,seed=42):
    result=df.iloc[ids][['patch_id','section']].copy().reset_index(drop=True)
    for name in ['split_id','scheme','fold']:result[name]=fold[name]
    result['model']=model;result['point_budget']=budget;result['seed']=seed
    targets=json.loads((HERE/'inputs/feature_schema.json').read_text())['targets']
    for j,target in enumerate(targets):
        result[target+'_true']=df.iloc[ids][target].to_numpy()
        result[target+'_pred']=pred[:,j]
    result['valid_prediction']=np.isfinite(pred).all(1)
    return result
def verify_protocol():
    for name,digest in json.loads((HERE/'PROTOCOL_FREEZE.json').read_text())['sha256'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:raise ValueError('Dataset integrity check failed: '+name)
