"""Target-independent corridor hypothesis from a lower-surface raster."""
import numpy as np

def boundary_row(q,count,n,cfg):
    w=cfg['profile_median_window_bins'];half=w//2
    supported=(count>=cfg['minimum_lower_points_per_cell'])&np.isfinite(q[:,1])
    smooth=np.full(len(n),np.nan)
    for j in range(half,len(n)-half):
        if supported[j-half:j+half+1].all():
            smooth[j]=np.median(q[j-half:j+half+1,1])
    halfs=cfg['transverse_slope_window_bins']//2
    slope=np.full(len(n),np.nan)
    for j in range(halfs,len(n)-halfs):
        a=smooth[j-halfs:j+halfs+1];x=n[j-halfs:j+halfs+1]-n[j]
        if np.isfinite(a).all():slope[j]=np.dot(x,a-a.mean())/np.dot(x,x)
    valid=supported&np.isfinite(slope)&(abs(slope)<=cfg['abs_transverse_slope_max']+1e-12)
    links=valid[:-1]&valid[1:]&(abs(np.diff(smooth))<=cfg['adjacent_smoothed_jump_max_m']+1e-12)
    starts=np.flatnonzero(valid&~np.r_[False,links])
    ends=np.flatnonzero(valid&~np.r_[links,False])
    options=[];dn=cfg['transverse_bin_m']
    for l,r in zip(starts,ends):
        left=n[l]-dn/2;right=n[r]+dn/2
        distance=max(left,0,-right)
        if right-left>=cfg['minimum_band_width_m']-1e-9 and distance<=cfg['seed_max_distance_from_PCA_zero_m']+1e-9:
            options.append((right-left,-abs((right+left)/2),l,r))
    if not options:return dict(known=False,left=np.nan,right=np.nan,center=np.nan,width=np.nan,left_reason='no_eligible_band',right_reason='no_eligible_band'),smooth,slope
    _,_,l,r=max(options)
    # Profile estimation loses a fixed stencil at each search edge. Flag that as censoring.
    stencil=halfs+half
    def reason(side):
        j=l if side=='left' else r
        k=j-1 if side=='left' else j+1
        if (side=='left' and j<=stencil) or (side=='right' and j>=len(n)-stencil-1):return 'search_censored'
        if not supported[k]:return 'insufficient_support'
        if not np.isfinite(slope[k]):return 'support_stencil'
        return 'slope_or_height_jump'
    lr,rr=reason('left'),reason('right')
    left=n[l]-dn/2;right=n[r]+dn/2
    return dict(known=(lr!='search_censored' and rr!='search_censored'),left=left,right=right,center=(left+right)/2,width=right-left,left_reason=lr,right_reason=rr),smooth,slope

def patch_membership(s_center,n_center,bounds,s0,s1,margin,cfg):
    lo=s_center-cfg['patch_half_length_m'];hi=s_center+cfg['patch_half_length_m']
    if lo<s0-1e-9 or hi>s1+1e-9:return False,'longitudinal_outside',np.nan
    ds=cfg['longitudinal_bin_m']
    start=max(0,int(np.floor((lo-s0)/ds+1e-10)))
    stop=min(len(bounds)-1,int(np.ceil((hi-s0)/ds-1e-10))-1)
    rows=bounds.iloc[start:stop+1]
    if rows.empty or not rows.known.all():return False,'unknown_boundary',np.nan
    half=cfg['core_half_width_m']+cfg['guard_width_m']
    clearance=min(float((n_center-half-rows.left).min()),float((rows.right-n_center-half).min()))
    return clearance>=margin-1e-9,'inside' if clearance>=margin-1e-9 else 'crosses_boundary_or_margin',clearance

def robust_centerline(s,n):
    good=np.isfinite(n)
    if good.sum()<8:return None
    x=s[good];y=n[good];origin=float(x.mean());scale=max(float(np.ptp(x))/2,1)
    u=(x-origin)/scale;X=np.c_[np.ones(len(u)),u,u*u];weights=np.ones(len(u))
    for _ in range(8):
        coef=np.linalg.lstsq(X*np.sqrt(weights[:,None]),y*np.sqrt(weights),rcond=None)[0]
        e=y-X@coef;sigma=max(.1,1.4826*np.median(abs(e-np.median(e))))
        weights=np.minimum(1,1.5*sigma/np.maximum(abs(e),1e-12))
    pred=X@coef;angles=np.degrees(np.arctan((coef[1]+2*coef[2]*u)/scale))
    return dict(origin=origin,scale=scale,coef=coef.tolist(),center_range_m=float(np.ptp(pred)),heading_range_deg=float(np.ptp(angles)),fit_residual_MAD_m=float(np.median(abs(y-pred-np.median(y-pred)))),valid_rows=int(good.sum()),max_abs_center_deviation_from_constant_m=float(np.max(abs(pred-np.median(pred)))))
