"""Re-extract profiles in full curvilinear coordinates and physically paired PCA windows."""
from pathlib import Path
import json,time
import numpy as np
import pandas as pd
from .alignment import Alignment
from .quality import evaluate
from .corridor import patch_membership,boundary_row
from .curvilinear import grid
HERE=Path(__file__).resolve().parent
R=None
class Surface:
    def __init__(self,data,kind,low):
        self.data=data;self.kind=kind
        self.s=data['pca_s'] if kind=='PCA' else data['arc_s']
        self.n=data['pca_n'] if kind=='PCA' else data['normal_n']
        self.low=low[np.argsort(self.s[low],kind='stable')]
        self.lows=self.s[self.low]
        self.raw=np.argsort(self.s,kind='stable');self.raws=self.s[self.raw]
    def window(self,ss,nc,raw=False,halfwidth=3):
        order,values=(self.raw,self.raws) if raw else (self.low,self.lows)
        l,r=np.searchsorted(values,[ss-1,ss+1]);ids=order[l:r]
        ids=ids[(self.n[ids]>=nc-halfwidth)&(self.n[ids]<nc+halfwidth)]
        return ids,self.s[ids]-ss,self.n[ids]-nc,self.data['z'][ids]
def main(output):
    global R
    R=Path(output).resolve()
    cfg=json.loads((HERE/'curvilinear_config.json').read_text());qcfg=json.loads((HERE/'geometry_config.json').read_text());bcfg=json.loads((HERE/'corridor_config.json').read_text())
    src=json.loads((R/'source_private.json').read_text());fit=json.loads((R/'axis_fit.json').read_text())
    axis=Alignment(fit,src['s_start'],src['s_last_start']+2)
    with np.load(R/'projected_points.npz') as a:data={k:a[k] for k in a.files}
    low={kind:np.load(R/f'surface_{kind}.npz')['point_index'] for kind in ['PCA','curve','curve_shifted']}
    surfaces={k:Surface(data,'PCA' if k=='PCA' else 'curve',low[k]) for k in low}
    bounds=pd.read_csv(R/'curved_boundaries.csv')
    # Recompute the boundary hypothesis as well as the surface for the alternate cell phase.
    a=low['curve_shifted'];q,c,s,n=grid(data['arc_s'][a],data['normal_n'][a],data['z'][a],axis.length)
    records=[]
    for i in range(len(s)):
        row,_,_=boundary_row(q[i],c[i],n,bcfg);records.append(dict(s_center=s[i],strip_index=i,**row))
    shifted_bounds=pd.DataFrame(records);shifted_bounds.to_csv(R/'shifted_curved_boundaries.csv',index=False)
    rows=[];rawprofiles=[];detrended=[];pairs=[];t0=time.time()
    def calculate(variant,pair_id,ss,nc,physical_s,physical_n,lowkey,profile_features,bnd,arc_ss,arc_nc):
        surf=surfaces[lowkey];ids,u,v,z=surf.window(ss,nc)
        angle=float(np.arctan(axis.d1(axis.inverse_arc(arc_ss))))
        if lowkey=='PCA':
            area=8.;physical_local=None
        else:
            ta,tb=axis.inverse_arc(np.array([arc_ss-1,arc_ss+1]))
            area=8-4*arc_nc*(np.arctan(axis.d1(tb))-np.arctan(axis.d1(ta)))
            dx=data['pca_s'][ids]-physical_s;dy=data['pca_n'][ids]-physical_n
            physical_local=(dx*np.cos(angle)+dy*np.sin(angle),-dx*np.sin(angle)+dy*np.cos(angle))
        qa,p,d=evaluate(u,v,z,qcfg,features=profile_features,physical_local=physical_local,area=area)
        row=dict(variant=variant,pair_id=pair_id,arc_s_center=arc_ss,normal_center=arc_nc,frame_s_center=ss,frame_n_center=nc,physical_PCA_s=physical_s,physical_PCA_n=physical_n,heading_relative_PCA_deg=float(np.degrees(angle)),core_planar_area_m2=area,profile_index=len(rawprofiles),**qa)
        if bnd is not None:
            ok,reason,clear=patch_membership(arc_ss,arc_nc,bnd,0,axis.length,.5,bcfg)
            row.update(ROI_inside=ok,ROI_reason=reason,ROI_clearance_m=clear,accepted_strict_ROI=qa['accepted_strict'] and ok)
        else:row.update(ROI_inside=False,ROI_reason='PCA_control_without_ROI',ROI_clearance_m=np.nan,accepted_strict_ROI=False)
        rows.append(row);rawprofiles.append(p);detrended.append(d)
        return row
    starts=np.arange(0,axis.length-2+1e-9,cfg['main_stride_m'])
    for k,start in enumerate(starts):
        ss=float(start+1)
        for nc in cfg['main_lateral_centers_m']:
            pair=f"{src['section']}_arc{start:.2f}_n{nc:+g}";x,y=axis.xy(ss,nc);x=float(x);y=float(y)
            a=calculate('main_curve',pair,ss,nc,x,y,'curve',True,bounds,ss,nc)
            b=calculate('paired_PCA',pair,x,y,x,y,'PCA',True,None,ss,nc)
            ci=surfaces['curve'].window(ss,nc,raw=True,halfwidth=2)[0]
            pi=surfaces['PCA'].window(x,y,raw=True,halfwidth=2)[0]
            common=len(np.intersect1d(ci,pi,assume_unique=True));union=len(ci)+len(pi)-common
            pairs.append(dict(pair_id=pair,arc_s_center=ss,normal_center=nc,physical_PCA_s=x,physical_PCA_n=y,raw_curve_count=len(ci),raw_PCA_count=len(pi),raw_core_common=common,raw_core_Jaccard=common/union if union else np.nan))
        if k%20==0:print('Paired stations',k+1,'/',len(starts),'elapsed',round(time.time()-t0),flush=True)
    for k,start in enumerate(starts):
        ss=float(start+1)
        for nc in cfg['main_lateral_centers_m']:
            pair=f"{src['section']}_arc{start:.2f}_n{nc:+g}";x,y=axis.xy(ss,nc)
            calculate('phase_shifted',pair,ss,nc,float(x),float(y),'curve_shifted',False,shifted_bounds,ss,nc)
        if k%40==0:print('Phase stations',k+1,'/',len(starts),'elapsed',round(time.time()-t0),flush=True)
    dense_starts=np.arange(0,axis.length-2+1e-9,cfg['dense_longitudinal_stride_m'])
    dense_n=np.arange(cfg['dense_lateral_range_m'][0],cfg['dense_lateral_range_m'][1]+1e-9,cfg['dense_lateral_spacing_m'])
    for k,start in enumerate(dense_starts):
        ss=float(start+1)
        for nc in dense_n:
            pair=f"{src['section']}_arc{start:.2f}_n{nc:+g}";x,y=axis.xy(ss,nc)
            calculate('dense_curve',pair,ss,float(nc),float(x),float(y),'curve',False,bounds,ss,float(nc))
        if k%10==0:print('Dense stations',k+1,'/',len(dense_starts),'elapsed',round(time.time()-t0),flush=True)
    df=pd.DataFrame(rows);df.to_csv(R/'windows.csv',index=False)
    np.savez_compressed(R/'profiles.npz',raw=np.array(rawprofiles),detrended=np.array(detrended))
    pd.DataFrame(pairs).to_csv(R/'pair_raw_membership.csv',index=False)
    finish_exports()
def finish_exports():
    df=pd.read_csv(R/'windows.csv')
    pair=pd.read_csv(R/'pair_raw_membership.csv')
    a=df[df.variant=='main_curve'].add_suffix('_curve').rename(columns={'pair_id_curve':'pair_id'})
    b=df[df.variant=='paired_PCA'].add_suffix('_PCA').rename(columns={'pair_id_PCA':'pair_id'})
    pair=pair.merge(a,on='pair_id',validate='one_to_one').merge(b,on='pair_id',validate='one_to_one')
    pair.to_csv(R/'paired_comparison.csv',index=False)
    summary=[]
    for name,g in df.groupby('variant',sort=False):
        summary.append(dict(variant=name,windows=len(g),support_ok=int(g.support_ok.sum()),guards_ok=int(g.guards_ok.sum()),all_span_bins_ok=int(g.span_strict_ok.sum()),all_IQR_bins_ok=int(g.IQR_strict_ok.sum()),geometry_original_ok=int(g.geometry_original_ok.sum()),geometry_strict_ok=int(g.geometry_strict_ok.sum()),accepted_original=int(g.accepted_original.sum()),accepted_strict=int(g.accepted_strict.sum()),ROI_inside=int(g.ROI_inside.sum()),accepted_strict_ROI=int(g.accepted_strict_ROI.sum()),median_max_span_m=g.max_core_span.replace(np.inf,np.nan).median()))
    pd.DataFrame(summary).to_csv(R/'summary.csv',index=False)
    fails=[]
    for name,g in df.groupby('variant'):
        for mode in ['original','strict']:
            for reason,n in g['first_failure_'+mode].value_counts().items():fails.append(dict(variant=name,QA=mode,first_failure=reason,windows=int(n)))
    pd.DataFrame(fails).to_csv(R/'sequential_attrition.csv',index=False)
    for name,g in df.groupby('variant'):
        g[g.accepted_strict_ROI].to_csv(R/f'accepted_{name}.csv',index=False)
    print(pd.DataFrame(summary).to_string(index=False),flush=True)
