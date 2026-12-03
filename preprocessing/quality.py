"""Shared explicit profile quality checks for newly extracted R4 windows."""
import numpy as np
from protocol_config import validate_geometry
from .geometry import bin_stats,guard_diagnostics,detrend,target_from_detrended,morphology,FEATURES,TARGETS
def evaluate(s,n,z,cfg,features=False,physical_local=None,area=8.):
    validate_geometry(cfg)
    core=(n>=-2)&(n<2);nn=n[core];zz=z[core]
    row=dict(point_count=int(core.sum()),profile_valid=0.,guard_valid=0.,guard_jump=np.inf,guard_slope=np.inf,core_valid=0.,core_span_pass=0.,core_iqr_pass=0.,max_core_span=np.inf,max_core_iqr=np.inf,boundary=True)
    row.update({k:np.nan for k in TARGETS})
    p=np.full(40,np.nan);v=p.copy()
    if len(zz)>=2:
        q,c=bin_stats(nn,zz,np.linspace(-2,2,21));valid=c>0
        span=q[:,4]-q[:,0];iqr=q[:,3]-q[:,2]
        row.update(core_valid=float(valid.mean()),core_span_pass=float(np.mean(valid&(span<=.12))),core_iqr_pass=float(np.mean(valid&(iqr<=.08))),max_core_span=float(np.nanmax(span)),max_core_iqr=float(np.nanmax(iqr)))
        guards=[guard_diagnostics(n,z,l,r,cfg) for l,r in [(-3,-2),(2,3)]]
        row.update(guard_valid=min(g[0] for g in guards),guard_jump=max(g[1] for g in guards),guard_slope=max(g[2] for g in guards))
        pq,pc=bin_stats(nn,zz,np.linspace(-2,2,41));pv=pc>0;row['profile_valid']=float(pv.mean())
        if len(zz)>=cfg['minimum_points'] and pv.mean()>=cfg['profile_valid_fraction']:
            p=np.interp(np.arange(40),np.flatnonzero(pv),pq[pv,1]);v=detrend(p,cfg)
            target=target_from_detrended(v,cfg)
            if target:row.update(target)
            if features:
                u,w=physical_local if physical_local is not None else (s,n)
                vals=morphology(u[core],w[core],zz)
                row.update(zip(FEATURES,vals));row['density']=len(zz)/area
    row['support_ok']=row['point_count']>=128 and row['profile_valid']>=.95 and row['core_valid']>=.95
    row['guards_ok']=row['guard_valid']>=.8 and row['guard_jump']<=.04 and row['guard_slope']<=.12
    row['span_original_ok']=row['core_span_pass']>=.95
    row['IQR_original_ok']=row['core_iqr_pass']>=.9
    row['span_strict_ok']=row['core_span_pass']>=1
    row['IQR_strict_ok']=row['core_iqr_pass']>=1
    row['component_ok']=bool(np.isfinite(row['RD']) and not row['boundary'] and .25<=row['RW']<=2.5)
    for name in ['original','strict']:
        rules=[('support',row['support_ok']),('guards',row['guards_ok']),('span',row['span_'+name+'_ok']),('IQR',row['IQR_'+name+'_ok'])]
        geom=all(ok for _,ok in rules);row['geometry_'+name+'_ok']=geom;row['accepted_'+name]=geom and row['component_ok']
        row['first_failure_'+name]=next((label for label,ok in rules+[('component',row['component_ok'])] if not ok),'accepted')
    return row,p,v
