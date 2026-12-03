"""Target-independent exact-footprint quality evidence for R5."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from .geometry import bin_stats

def phase_edges(phase,width=.2):
    if abs(phase)<1e-12:return np.linspace(-2,2,21)
    inner=np.arange(-2+phase,2-1e-10,width)
    return np.r_[-2,inner,2.]

def phase_checks(n,z,cfg):
    rows=[]
    primary=cfg['primary_phases_m']
    for phase in cfg['sensitivity_phases_m']:
        q,c=bin_stats(n,z,phase_edges(phase,cfg['phase_bin_width_m']))
        span=q[:,4]-q[:,0];iqr=q[:,3]-q[:,2]
        support=c>=cfg['phase_min_points']
        ok=support&(span<=cfg['span_limit_m']+1e-9)&(iqr<=cfg['IQR_limit_m']+1e-9)
        rows.append(dict(phase_m=phase,primary=any(abs(phase-v)<1e-10 for v in primary),bins=len(c),minimum_points=int(c.min()),support_ok=bool(support.all()),span_ok=bool(np.all(span<=cfg['span_limit_m']+1e-9)),IQR_ok=bool(np.all(iqr<=cfg['IQR_limit_m']+1e-9)),all_ok=bool(ok.all()),max_span_m=float(np.nanmax(span)),max_IQR_m=float(np.nanmax(iqr))))
    return rows

def clipped_membership(s,n,z,ss,nc,section_s0,cfg):
    # s,n are relative to the patch centre; R3 cells are in original section coordinates.
    gs=s+ss;gn=n+nc
    si=np.floor((gs-section_s0)/cfg['clip_grid_s_m']).astype(int)
    ni=np.floor((gn+24)/cfg['clip_grid_n_m']).astype(int)
    keys=np.c_[si,ni];unique,group=np.unique(keys,axis=0,return_inverse=True)
    code=np.full(len(z),4,dtype='uint8');stats=[]
    for k,(i,j) in enumerate(unique):
        ids=np.flatnonzero(group==k)
        x0=section_s0+i*cfg['clip_grid_s_m'];y0=-24+j*cfg['clip_grid_n_m']
        area=max(0,min(ss+1,x0+cfg['clip_grid_s_m'])-max(ss-1,x0))*max(0,min(nc+2,y0+cfg['clip_grid_n_m'])-max(nc-2,y0))
        minimum=max(cfg['clip_min_points_floor'],int(np.ceil(cfg['clip_reference_min_points']*area/cfg['clip_reference_area_m2']-1e-9)))
        q=np.quantile(z[ids],[.1,.25,.75,.9]);span=q[3]-q[0];iqr=q[2]-q[1]
        compact=len(ids)>=minimum and span<=cfg['span_limit_m']+1e-9 and iqr<=cfg['IQR_limit_m']+1e-9
        if compact:
            code[ids]=5;good=(z[ids]>=q[0]-cfg['clip_height_padding_m']-1e-9)&(z[ids]<=q[3]+cfg['clip_height_padding_m']+1e-9)
            code[ids[good]]=6
        stats.append(dict(strip=int(i),transverse_cell=int(j),points=len(ids),minimum_points=minimum,area_m2=area,span_m=float(span),IQR_m=float(iqr),compact=compact))
    return dict(exact_compatible_fraction=float(np.mean(code==6)),exact_heterogeneous_count=int((code==4).sum()),exact_height_incompatible_count=int((code==5).sum()),clipped_cells=len(unique)),code,stats

def _distribution(mid,cfg):
    if len(mid)<2:return dict(distributed=False,s_span_m=0.,n_span_m=0.,minor_span_m=0.,cells=0,midpoints=len(mid))
    mid=np.unique(mid,axis=0)
    if len(mid)<2:return dict(distributed=False,s_span_m=0.,n_span_m=0.,minor_span_m=0.,cells=1,midpoints=len(mid))
    ranges=np.quantile(mid,.9,axis=0)-np.quantile(mid,.1,axis=0)
    centered=mid-mid.mean(0);_,v=np.linalg.eigh(centered.T@centered/len(mid))
    projection=centered@v[:,0];minor=float(np.quantile(projection,.9)-np.quantile(projection,.1))
    cells=len(np.unique(np.floor((mid+np.array([1,2]))/cfg['distributed_cell_m']).astype(int),axis=0))
    yes=cells>=cfg['distributed_min_cells'] and ranges[0]>=cfg['distributed_min_s_span_m']-1e-9 and ranges[1]>=cfg['distributed_min_n_span_m']-1e-9 and minor>=cfg['distributed_min_minor_axis_span_m']-1e-9
    return dict(distributed=bool(yes),s_span_m=float(ranges[0]),n_span_m=float(ranges[1]),minor_span_m=minor,cells=cells,midpoints=len(mid))

def modal_evidence(res,cfg):
    step=cfg['modal_histogram_bin_m'];band=cfg['modal_peak_band_halfwidth_m'];h=cfg['modal_KDE_bandwidth_m']
    lo,hi=np.quantile(res,[.001,.999]);edges=np.arange(lo-3*h,hi+3*h+step,step)
    hist,_=np.histogram(res,bins=edges);x=(edges[:-1]+edges[1:])/2
    density=gaussian_filter1d(hist.astype(float),h/step,mode='constant')
    peaks,_=find_peaks(density,prominence=cfg['modal_min_peak_prominence_fraction']*density.max())
    pairs=[]
    for k,a in enumerate(peaks):
        for b in peaks[k+1:]:
            if x[b]-x[a]<cfg['modal_min_peak_separation_m']-1e-9:continue
            ratio=float(density[a:b+1].min()/min(density[a],density[b]))
            masses=[float(np.mean(abs(res-x[j])<=band+1e-9)) for j in [a,b]]
            if ratio<=cfg['modal_max_valley_to_smaller_peak'] and min(masses)>=cfg['modal_min_band_mass_fraction']:
                pairs.append(dict(low=float(x[a]),high=float(x[b]),valley_ratio=ratio,minimum_mass=min(masses)))
    return pairs,dict(x=x,density=density)

def near_levels(s,n,z,Ss,Sn,cfg):
    points=np.c_[s,n,z]
    points=np.unique(points,axis=0) # detector support counts unique XYZ only
    xy=points[:,:2];res=points[:,2]-Ss*points[:,0]-Sn*points[:,1]
    res=res-np.median(res)
    modes,density=modal_evidence(res,cfg)
    tree=cKDTree(xy)
    pairs=tree.query_pairs(cfg['near_pair_max_query_XY_m']+1e-9,output_type='ndarray')
    if len(pairs):
        dist=np.linalg.norm(xy[pairs[:,0]]-xy[pairs[:,1]],axis=1)
        gap=abs(res[pairs[:,0]]-res[pairs[:,1]])
        potential=gap>=min(cfg['pair_sensitivity_height_m'])-1e-9
        pairs=pairs[potential];dist=dist[potential];gap=gap[potential]
    else:dist=gap=np.empty(0)
    support=np.zeros(len(points),int)
    endpoints=np.unique(pairs) if len(pairs) else np.empty(0,int)
    if len(endpoints):
        neighbors=tree.query_ball_point(xy[endpoints],cfg['level_support_radius_m'])
        for own,nb in zip(endpoints,neighbors):
            nb=np.asarray(nb,int);nb=nb[nb!=own]
            support[own]=np.sum(abs(res[nb]-res[own])<=cfg['level_support_height_halfband_m']+1e-9)
    supported=(support[pairs[:,0]]>=cfg['level_support_min_other_unique_points'])&(support[pairs[:,1]]>=cfg['level_support_min_other_unique_points']) if len(pairs) else np.zeros(0,bool)
    modal_supported=np.zeros(len(pairs),bool)
    if len(pairs):
        ares=res[pairs[:,0]];bres=res[pairs[:,1]];band=cfg['modal_peak_band_halfwidth_m']
        for m in modes:
            modal_supported|=((abs(ares-m['low'])<=band+1e-9)&(abs(bres-m['high'])<=band+1e-9))|((abs(bres-m['low'])<=band+1e-9)&(abs(ares-m['high'])<=band+1e-9))
    variants=[];primary_mid=np.empty((0,2));primary_pairs=np.empty((0,2),int)
    for radius in cfg['pair_sensitivity_XY_m']:
        for height in cfg['pair_sensitivity_height_m']:
            good=supported&modal_supported&(dist<=radius+1e-9)&(gap>=height-1e-9)
            chosen=pairs[good];mid=(xy[chosen[:,0]]+xy[chosen[:,1]])/2 if len(chosen) else np.empty((0,2))
            d=_distribution(mid,cfg);d['distributed']=bool(d['distributed'] and len(chosen)>=cfg['distributed_min_pairs'])
            d.update(XY_m=radius,height_gap_m=height,supported_pairs=len(chosen))
            variants.append(d)
            if abs(radius-cfg['near_pair_XY_m'])<1e-10 and abs(height-cfg['near_pair_height_gap_m'])<1e-10:
                primary_mid=mid;primary_pairs=chosen;primary=d.copy()
    summary=dict(distributed_level_ambiguity=primary['distributed'],near_supported_pairs=primary['supported_pairs'],near_pair_cells=primary['cells'],near_s_span_m=primary['s_span_m'],near_n_span_m=primary['n_span_m'],near_minor_span_m=primary['minor_span_m'],unique_detector_points=len(points))
    summary.update(separated_modal_pairs=len(modes),minimum_modal_valley_ratio=min((m['valley_ratio'] for m in modes),default=np.nan),rough_close_pairs=int(np.sum(supported&(dist<=cfg['near_pair_XY_m']+1e-9)&(gap>=cfg['near_pair_height_gap_m']-1e-9))))
    return summary,variants,dict(points=points,primary_pairs=primary_pairs,midpoints=primary_mid,residual=res,modes=modes,**density)

def jump_checks(s,n,z,profile,cfg):
    ix=np.flatnonzero(abs(np.diff(profile))>cfg['jump_threshold_m']+1e-9);rows=[]
    for j in ix:
        location=-2+(j+1)*.1;sign=float(np.sign(profile[j+1]-profile[j]))
        left=(n>=location-cfg['jump_side_width_m'])&(n<location)
        right=(n>=location)&(n<location+cfg['jump_side_width_m'])
        dif=[];valid=[]
        for k in range(8):
            strip=(s>=-1+k*.25)&(s<-1+(k+1)*.25)
            a=z[left&strip];b=z[right&strip]
            good=len(a)>=cfg['jump_min_points_per_side'] and len(b)>=cfg['jump_min_points_per_side']
            valid.append(good);dif.append(float(np.median(b)-np.median(a)) if good else np.nan)
        differences=np.array(dif);v=np.isfinite(differences)
        same=float(np.mean(sign*differences[v]>0)) if v.any() else 0.
        signed_median=float(np.median(sign*differences[v])) if v.any() else np.nan
        quantile_delta=np.quantile(z[right],[.2,.5,.8])-np.quantile(z[left],[.2,.5,.8]) if left.any() and right.any() else np.full(3,np.nan)
        coherent=bool(v.sum()>=cfg['jump_min_valid_substrips'] and same>=cfg['jump_sign_fraction'] and signed_median>=cfg['jump_median_height_min_m']-1e-9 and np.all(sign*quantile_delta>0) and sign*quantile_delta[1]>=cfg['jump_median_height_min_m']-1e-9)
        reason='coherent_observed_transition' if coherent else ('insufficient_disjoint_strip_support' if v.sum()<cfg['jump_min_valid_substrips'] else 'quantile_or_longitudinal_inconsistency')
        row=dict(jump_bin=int(j),n_location_m=float(location),raw_z20_jump_m=float(profile[j+1]-profile[j]),valid_substrips=int(v.sum()),same_sign_fraction=same,signed_median_delta_m=signed_median,delta_z20_m=float(quantile_delta[0]),delta_z50_m=float(quantile_delta[1]),delta_z80_m=float(quantile_delta[2]),coherent=coherent,reason=reason)
        for k in range(8):row[f'strip_{k}_median_delta_m']=dif[k]
        rows.append(row)
    return dict(internal_jump_count=len(rows),all_jumps_coherent=all(r['coherent'] for r in rows),supported_jump_count=sum(r['coherent'] for r in rows)),rows
