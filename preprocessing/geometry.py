"""Reconstruct geometry from LAS 1.2 XYZ; never execute archived code or models."""
from pathlib import Path
import argparse, csv, hashlib, json, struct, sys, time
import numpy as np
import pandas as pd
from scipy.ndimage import grey_closing, maximum_filter1d, percentile_filter
from scipy.signal import savgol_filter

HERE=Path(__file__).resolve().parent
FEATURES=['RMSz','IQRz','MADz','Ss','Sn','kappa1','kappa2','As','density','planarity']
TARGETS=['Dmean','RD','RA','RW']

def read_las(path):
    with path.open('rb') as f: b=f.read(227)
    if b[:4]!=b'LASF' or tuple(b[24:26])!=(1,2) or b[104]!=2:
        raise ValueError('This reader requires uncompressed LAS 1.2 format 2: '+str(path))
    off=struct.unpack_from('<I',b,96)[0]; rec=struct.unpack_from('<H',b,105)[0]
    count=struct.unpack_from('<I',b,107)[0]
    scale=np.array(struct.unpack_from('<3d',b,131));offset=np.array(struct.unpack_from('<3d',b,155))
    if path.stat().st_size<off+count*rec:raise ValueError('Truncated LAS')
    dt=np.dtype({'names':['X','Y','Z'],'formats':['<i4']*3,'offsets':[0,4,8],'itemsize':rec})
    a=np.memmap(path,mode='r',offset=off,dtype=dt,shape=(count,))
    xyz=np.column_stack([a[k]*scale[j]+offset[j] for j,k in enumerate(['X','Y','Z'])])
    if not np.isfinite(xyz).all():raise ValueError('Non-finite coordinates')
    return xyz,dict(points=count,point_format=2,record_length=rec,scale=scale.tolist(),offset=offset.tolist())

def road_frame(xyz):
    sample=xyz[::max(1,len(xyz)//250000),:2]
    origin=sample.mean(0);centered=sample-origin
    _,v=np.linalg.eigh(centered.T@centered/len(sample));es=v[:,-1]
    if es[0]<0:es=-es
    en=np.array([-es[1],es[0]])
    uv=(xyz[:,:2]-origin)@np.column_stack([es,en])
    lo,hi=np.quantile(uv[:,0],[.1,.9]);n0=np.median(uv[(uv[:,0]>=lo)&(uv[:,0]<=hi),1])
    uv[:,1]-=n0
    return uv,dict(origin_xy=origin.tolist(),e_s=es.tolist(),e_n=en.tolist(),transverse_shift=float(n0))

def lower_surface(s,n,z,cell,tolerance,origin_s=None):
    origin_s=float(s.min()) if origin_s is None else origin_s
    ij=np.column_stack([np.floor((s-origin_s)/cell),np.floor((n+12)/cell)]).astype(np.int64)
    _,group=np.unique(ij,axis=0,return_inverse=True)
    minima=np.full(group.max()+1,np.inf);np.minimum.at(minima,group,z)
    return z<=minima[group]+tolerance

def bin_stats(n,z,edges):
    ix=np.searchsorted(edges,n,side='right')-1;nb=len(edges)-1
    q=np.full((nb,5),np.nan);counts=np.zeros(nb,int)
    for j in range(nb):
        a=z[ix==j];counts[j]=len(a)
        if len(a):q[j]=np.quantile(a,[.1,.2,.25,.75,.9])
    return q,counts

def guard_diagnostics(n,z,left,right,cfg):
    edges=np.linspace(left,right,round((right-left)/cfg['guard_bin_m'])+1)
    q,c=bin_stats(n,z,edges);valid=c>0
    x=(edges[:-1]+edges[1:])/2
    slope=float(np.polyfit(x[valid],q[valid,1],1)[0]) if valid.sum()>=2 else np.inf
    adjacent=valid[:-1]&valid[1:]
    jump=float(np.max(np.abs(np.diff(q[:,1]))[adjacent])) if adjacent.any() else np.inf
    return float(valid.mean()),jump,abs(slope)

def detrend(profile,cfg):
    smooth=savgol_filter(profile,cfg['savgol_window_bins'],cfg['savgol_polyorder'],mode='nearest')
    x=np.arange(len(smooth))*cfg['profile_bin_m'];coef=np.polyfit(x,smooth,1)
    for _ in range(3):
        residual=smooth-np.polyval(coef,x);mask=residual>=np.quantile(residual,.7)
        if mask.sum()>=3:coef=np.polyfit(x[mask],smooth[mask],1)
    return smooth-np.polyval(coef,x)

def target_from_detrended(v,cfg,window=None,percentile=None):
    w=window or cfg['reference_window_bins'];pct=percentile or cfg['reference_B_percentile']
    envelope=maximum_filter1d(v,size=w,mode='nearest')
    a=np.clip(grey_closing(v,size=w,mode='nearest'),v,envelope)
    b=percentile_filter(v,percentile=pct,size=w,mode='nearest')
    b=savgol_filter(b,cfg['savgol_window_bins'],cfg['savgol_polyorder'],mode='nearest')
    b=np.clip(b,v,envelope)
    da=np.maximum(a-v,0);db=np.maximum(b-v,0);dc=np.minimum(da,db)
    peak=int(np.argmax(dc));tau=max(cfg['component_threshold_floor_m'],cfg['component_threshold_peak_fraction']*dc[peak])
    if dc[peak]<=tau:return None
    l=r=peak
    while l>0 and dc[l-1]>=tau:l-=1
    while r<len(dc)-1 and dc[r+1]>=tau:r+=1
    boundary=l==0 or r==len(dc)-1
    dx=cfg['profile_bin_m'];x=(np.arange(len(v))+.5)*dx
    xl=x[l] if l==0 else x[l-1]+dx*(tau-dc[l-1])/(dc[l]-dc[l-1])
    xr=x[r] if r==len(dc)-1 else x[r]+dx*(dc[r]-tau)/(dc[r]-dc[r+1])
    xx=np.r_[xl,x[l:r+1],xr];width=xr-xl
    rd=float(np.quantile(dc[l:r+1],.95))
    area=float(np.trapezoid(np.interp(xx,x,dc),xx))
    out=dict(Dmean=area/width,RD=rd,RA=area,RW=width,boundary=boundary,tau=tau,component_left_m=xl-2,component_right_m=xr-2)
    for key,depth in [('A',da),('B',db)]:
        out['RD_'+key]=float(np.quantile(depth[l:r+1],.95))
        out['RA_'+key]=float(np.trapezoid(np.interp(xx,x,depth),xx))
    return out

def morphology(s,n,z):
    X=np.column_stack([np.ones(len(s)),s,n]);mask=np.ones(len(s),bool)
    for _ in range(4):
        coef=np.linalg.lstsq(X[mask],z[mask],rcond=None)[0];res=z-X@coef
        mad=np.median(np.abs(res-np.median(res)));new=np.abs(res-np.median(res))<=max(.003,3.5*1.4826*mad)
        if new.sum()<12:break
        mask=new
    # Features describe all low-surface points; the clipped fit estimates their trend only.
    res=z-X@coef;sd=res.std();skew=float(np.mean(((res-res.mean())/sd)**3)) if sd>1e-12 else 0.
    Q=np.column_stack([np.ones(len(s)),s,n,s*s,s*n,n*n]);q=np.linalg.lstsq(Q[mask],z[mask],rcond=None)[0]
    gradient=q[1:3];I=np.eye(2)+np.outer(gradient,gradient)
    II=np.array([[2*q[3],q[4]],[q[4],2*q[5]]])/np.sqrt(1+gradient@gradient)
    k=np.sort(np.linalg.eigvals(np.linalg.solve(I,II)).real)
    cov=np.cov(np.column_stack([s,n,z]),rowvar=False);eig=np.linalg.eigvalsh(cov)
    return [float(np.sqrt(np.mean(res**2))),float(np.quantile(res,.75)-np.quantile(res,.25)),float(np.median(np.abs(res-np.median(res)))),float(coef[1]),float(coef[2]),float(k[1]),float(k[0]),skew,len(z)/8,float((eig[1]-eig[0])/max(eig[2],1e-12))]

def balanced_points(s,n,z,budget):
    mask=np.abs(z-np.median(z))<=.15
    s=s[mask];n=n[mask];z=z[mask]
    # Rank points within each 8x8 cell, then round-robin across cells.
    ids=np.clip(((s+1)/2*8).astype(int),0,7)*8+np.clip(((n+2)/4*8).astype(int),0,7)
    lists=[]
    for k in range(64):
        a=np.flatnonzero(ids==k)
        if len(a):lists.append(a[np.lexsort((z[a],n[a],s[a]))])
    ordering=[]
    for j in range(max(map(len,lists))):
        ordering.extend(int(a[j]) for a in lists if len(a)>j)
        if len(ordering)>=budget:break
    order=np.array(ordering[:budget],int)
    if len(order)<budget:order=np.resize(order,budget)
    return np.column_stack([s[order]/2,n[order]/4,(z[order]-np.median(z))/.10]).astype('float32')

def support_mask(frame,cfg):
    m=(frame.point_count>=cfg['minimum_points'])&(frame.profile_valid>=cfg['profile_valid_fraction'])
    m &= (frame.guard_valid>=cfg['guard_valid_fraction'])&(frame.guard_jump<=cfg['guard_max_jump_m'])&(frame.guard_slope<=cfg['guard_max_abs_slope'])
    m &= (frame.core_valid>=cfg['core_valid_fraction'])&(frame.core_span_pass>=cfg['core_span_pass_fraction'])&(frame.core_iqr_pass>=cfg['core_iqr_pass_fraction'])
    return m

def accepted_mask(frame,cfg):
    lo,hi=cfg['component_width_range_m']
    return support_mask(frame,cfg)&frame.RD.notna()&(~frame.boundary.fillna(True).astype(bool))&frame.RW.between(lo,hi)

