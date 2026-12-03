"""Paired section-cluster uncertainty for fixed LOSO predictions.

The estimand is a difference in pooled MAE (model minus comparator). A section
is resampled as a whole; windows are never treated as independent bootstrap units.
This describes the sampled corridor, not uncertainty across independent roads.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from io_utils import read_csv


def compare(files,output,model='XGBoost',baseline='TrainingMean',replicates=10000,seed=2026):
    if replicates<100:raise ValueError('At least 100 resamples are required.')
    out=Path(output);out.mkdir(parents=True,exist_ok=False)
    d=pd.concat([read_csv(p,low_memory=False) for p in files],ignore_index=True)
    d=d[(d.scheme=='LOSO')&(d.seed==42)]
    a=d[d.model==model];b=d[d.model==baseline]
    keys=['section','patch_id','split_id']
    if a.duplicated(keys).any() or b.duplicated(keys).any():raise ValueError('Select one point budget and seed per model.')
    paired=a.merge(b,on=keys,suffixes=('_model','_baseline'),validate='one_to_one')
    if len(paired)!=len(a) or len(paired)!=len(b) or len(paired)==0:raise ValueError('Models must cover identical held-out windows.')
    sections=sorted(paired.section.unique());n=len(sections)
    if n<3:raise ValueError('At least three held-out sections are required.')
    rng=np.random.default_rng(seed);draws=rng.integers(0,n,size=(replicates,n))
    results=[];details=[]
    for target in ['Dmean','RD','RA','RW']:
        y=paired[target+'_true_model'].to_numpy();yb=paired[target+'_true_baseline'].to_numpy()
        np.testing.assert_allclose(y,yb,atol=1e-12,rtol=0)
        e1=abs(paired[target+'_pred_model'].to_numpy()-y);e0=abs(paired[target+'_pred_baseline'].to_numpy()-y)
        if not np.isfinite(np.r_[e1,e0]).all():raise ValueError('Paired comparison requires full finite coverage.')
        counts=[];sums=[];means=[]
        for section in sections:
            mask=paired.section.to_numpy()==section;delta=float(np.mean(e1[mask]-e0[mask]))
            counts.append(int(mask.sum()));sums.append(float(np.sum(e1[mask]-e0[mask])));means.append(delta)
            details.append(dict(target=target,section=section,n=int(mask.sum()),model_MAE=float(e1[mask].mean()),
                                baseline_MAE=float(e0[mask].mean()),MAE_difference=delta))
        counts=np.asarray(counts);sums=np.asarray(sums)
        boots=sums[draws].sum(1)/counts[draws].sum(1)
        ci=np.quantile(boots,[.025,.975])
        results.append(dict(target=target,model=model,baseline=baseline,n_windows=len(paired),n_sections=n,
                            model_pooled_MAE=float(e1.mean()),baseline_pooled_MAE=float(e0.mean()),
                            pooled_MAE_difference=float(np.mean(e1-e0)),ci_lower=float(ci[0]),ci_upper=float(ci[1]),
                            sections_improved=int((np.asarray(means)<0).sum()),replicates=replicates,seed=seed))
    pd.DataFrame(results).to_csv(out/'paired_summary.csv',index=False,float_format='%.17g')
    pd.DataFrame(details).to_csv(out/'paired_sections.csv',index=False,float_format='%.17g')
    (out/'METHOD.json').write_text(json.dumps(dict(method='paired percentile bootstrap of section clusters',
        estimand='pooled MAE(model) minus pooled MAE(baseline)',predictions_refitted=False,
        units={'Dmean':'m','RD':'m','RA':'m^2','RW':'m'},scope='available sections of one corridor; not independent-road uncertainty'),indent=2)+'\n')
    return pd.DataFrame(results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--predictions',nargs='+',required=True);p.add_argument('--output',required=True)
    p.add_argument('--model',default='XGBoost');p.add_argument('--baseline',default='TrainingMean')
    a=p.parse_args();print(compare(a.predictions,a.output,a.model,a.baseline).to_string(index=False))
