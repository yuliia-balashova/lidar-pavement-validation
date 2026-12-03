"""Conservative, one-sided isolation test on raw measurements.

This is a new operational rule, not recovered sensor metadata or ground truth.
Well-supported low surfaces are deliberately retained for patch-level QA.
"""
import numpy as np
from scipy.spatial import cKDTree

def neighbourhood_stats(xy,z,cfg):
    k=cfg['k_neighbors'];chunk=cfg['chunk_size'];N=len(z)
    if N<k+2:raise ValueError('Insufficient raw points for configured neighbours')
    tree=cKDTree(xy)
    median=np.full(N,np.nan,dtype='float64');mad=np.full(N,np.nan,dtype='float64')
    count=np.zeros(N,dtype='uint8');compatible_knn=np.zeros(N,dtype='uint8')
    for start in range(0,N,chunk):
        stop=min(N,start+chunk);own=np.arange(start,stop)
        distance,ix=tree.query(xy[start:stop],k=k+1,distance_upper_bound=cfg['maximum_radius_m'],workers=2)
        distance[ix==own[:,None]]=np.inf
        order=np.argsort(distance,axis=1,kind='stable')[:,:k]
        distance=np.take_along_axis(distance,order,axis=1);ix=np.take_along_axis(ix,order,axis=1)
        valid=np.isfinite(distance)&(ix<N)
        zz=z[np.minimum(ix,N-1)].copy();zz[~valid]=np.nan
        # Sparse neighbourhoods are left untouched and recorded as unsupported.
        supported=valid.sum(1)>=cfg['minimum_neighbors']
        local=np.full(stop-start,np.nan);scale=np.full(stop-start,np.nan)
        if supported.any():
            local[supported]=np.nanmedian(zz[supported],axis=1)
            scale[supported]=np.nanmedian(abs(zz[supported]-local[supported,None]),axis=1)
        median[start:stop]=local;mad[start:stop]=scale;count[start:stop]=valid.sum(1)
        compatible_knn[start:stop]=np.sum(valid&(np.abs(zz-z[start:stop,None])<=cfg['compatible_height_m']+1e-9),axis=1)
    # Height support is searched over the ENTIRE cylinder, not only nearest k.
    # A real secondary surface can be a minority among the closest XY returns.
    smallest=min(cfg['sensitivity_floors_m']+[cfg['lower_gap_floor_m']])
    limit=np.maximum(smallest,cfg['robust_sigma_multiplier']*1.4826*mad)
    potential=(count>=cfg['minimum_neighbors'])&(median-z>limit+1e-9)
    compatible=np.full(N,-1,dtype='int32')
    candidates=np.flatnonzero(potential)
    for start in range(0,len(candidates),4096):
        ids=candidates[start:start+4096]
        neighbours=tree.query_ball_point(xy[ids],r=cfg['maximum_radius_m'],workers=2)
        for own,nb in zip(ids,neighbours):
            nb=np.asarray(nb,dtype=int);nb=nb[nb!=own]
            compatible[own]=int(np.sum(abs(z[nb]-z[own])<=cfg['compatible_height_m']+1e-9))
    return dict(local_median=median,local_mad=mad,neighbor_count=count,
                compatible_count=compatible,compatible_knn_count=compatible_knn,
                minimum_floor_computed=smallest)

def removal_mask(z,stats,cfg,floor=None):
    floor=cfg['lower_gap_floor_m'] if floor is None else floor
    if floor<stats['minimum_floor_computed']:raise ValueError('Recompute cylinder support for the smaller floor')
    threshold=np.maximum(floor,cfg['robust_sigma_multiplier']*1.4826*stats['local_mad'])
    return ((stats['neighbor_count']>=cfg['minimum_neighbors'])&
            (stats['local_median']-z>threshold+1e-9)&
            (stats['compatible_count']>=0)&
            (stats['compatible_count']<cfg['minimum_compatible_neighbors']))
