"""Evaluate explicit prediction files in SI units, keeping schemes/seeds separate."""
from pathlib import Path
from io_utils import read_csv
import argparse,json
import numpy as np,pandas as pd

TARGETS=['Dmean','RD','RA','RW']
def score(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);sst=np.sum((y-y.mean())**2)
    return {'MAE':float(np.mean(abs(y-p))),'RMSE':float(np.sqrt(np.mean((y-p)**2))), 'R2':float(1-np.sum((y-p)**2)/sst) if sst>0 else np.nan}
def evaluate(files,destination,dataset=None):
    out=Path(destination);out.mkdir(parents=True,exist_ok=False)
    d=pd.concat([read_csv(p,low_memory=False) for p in files],ignore_index=True)
    if 'point_budget' not in d and 'budget' in d:d=d.rename(columns={'budget':'point_budget'})
    if 'scheme' not in d:
        if dataset is None:raise ValueError('Provide --dataset to identify validation schemes.')
        schemes={f['split_id']:f['scheme'] for f in json.loads((Path(dataset)/'splits.json').read_text())};d['scheme']=d.split_id.map(schemes)
    keys=['model','point_budget','seed','scheme']
    if d[keys+['split_id','patch_id']].isna().any().any():raise ValueError('Incomplete prediction identities.')
    if d.duplicated(keys+['split_id','patch_id']).any():raise ValueError('Duplicate predictions: do not supply both a combined file and its per-fold files.')
    rows=[];summaries=[]
    for kk,g in d.groupby(keys,sort=True):
        for t in TARGETS:
            valid=np.isfinite(g[t+'_pred'])&np.isfinite(g[t+'_true']);a=g[valid]
            if not len(a):continue
            fold=[]
            for sid,h in a.groupby('split_id'):
                q=score(h[t+'_true'],h[t+'_pred']);fold.append(q);rows.append({**dict(zip(keys,kk)),'split_id':sid,'target':t,'n':len(h),'target_mean':h[t+'_true'].mean(),'target_sd':h[t+'_true'].std(),**q})
            q=score(a[t+'_true'],a[t+'_pred']);summaries.append({**dict(zip(keys,kk)),'target':t,'n_test_occurrences':len(g),'n_predicted':len(a),'coverage':len(a)/len(g),**{'pooled_'+k:v for k,v in q.items()},**{'macro_'+k:float(np.mean([x[k] for x in fold])) for k in q}})
    pd.DataFrame(rows).to_csv(out/'fold_metrics.csv',index=False);pd.DataFrame(summaries).to_csv(out/'summary.csv',index=False)
    (out/'UNITS_AND_SCOPE.txt').write_text('Depth/width errors are in metres; RA errors are in square metres. R2 is dimensionless. Repeated random test occurrences are not independent physical examples. Macro means give each outer fold equal weight. No field-accuracy inference is supplied by these errors against geometric pseudo-labels.\n')
    return pd.DataFrame(summaries)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--predictions',nargs='+',required=True);p.add_argument('--output',required=True);p.add_argument('--dataset');a=p.parse_args();evaluate(a.predictions,a.output,a.dataset)
