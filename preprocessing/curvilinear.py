"""Optional full curvilinear sensitivity check on an already processed crop."""
from pathlib import Path
import json
import shutil
import numpy as np
import pandas as pd
from io_utils import read_csv,sha256
from .geometry import read_las,road_frame
from .alignment import Alignment
from .corridor import robust_centerline,boundary_row
from .raster import grouped_grid


def grid(s,n,z,length,ds=2,dn=.25):
    return grouped_grid(s,n,z,0,length,ds,dn)


def surface(s,n,z,origin_s,origin_n):
    key=np.c_[np.floor((s-origin_s)/.25),np.floor((n-origin_n)/.25)].astype('int64')
    _,group=np.unique(key,axis=0,return_inverse=True)
    mins=np.full(group.max()+1,np.inf);np.minimum.at(mins,group,z)
    return np.flatnonzero(z<=mins[group]+.06)


def run(file,section_root,output):
    file,source,out=Path(file),Path(section_root),Path(output)
    src=json.loads((source/'source_private.json').read_text())
    if sha256(file)!=src['sha256']:raise ValueError('Raw file differs from the processed section.')
    bounds=read_csv(source/'boundaries_local.csv')
    fit=robust_centerline(bounds.s_center.to_numpy(),bounds.center.where(bounds.known).to_numpy())
    if fit is None:raise ValueError('At least eight supported corridor midpoints are required.')
    out.mkdir(parents=True,exist_ok=False)
    (out/'axis_fit.json').write_text(json.dumps(fit,indent=2)+'\n')
    shutil.copyfile(source/'source_private.json',out/'source_private.json')
    axis=Alignment(fit,src['s_start'],src['s_last_start']+2)
    xyz,_=read_las(file);uv,_=road_frame(xyz);raw_s,raw_n=uv.T
    removed=np.load(source/'removed_points.npz',allow_pickle=False)['source_point_id']
    bad=np.zeros(len(xyz),bool);bad[removed]=True
    pool=(raw_s>=axis.tmin)&(raw_s<axis.tmax)&(abs(raw_n)<=24)&~bad
    ids=np.flatnonzero(pool);arc,n,t,inside,minh=axis.project(raw_s[ids],raw_n[ids])
    use=inside&(abs(n)<=24);excluded=int((~inside).sum())
    ids,arc,n,t=ids[use],arc[use],n[use],t[use]
    xb,yb=axis.xy(arc,n);error=np.hypot(xb-raw_s[ids],yb-raw_n[ids]);jac=1-axis.curvature(t)*n
    if error.max()>=1e-7 or jac.min()<=0:raise ValueError('Curvilinear projection failed coordinate validity checks.')
    data=dict(source_point_id=ids,arc_s=arc,normal_n=n,pca_s=raw_s[ids],pca_n=raw_n[ids],z=xyz[ids,2])
    np.savez_compressed(out/'projected_points.npz',**data)
    for name,sc,nc,os_,on_ in [('PCA',data['pca_s'],data['pca_n'],src['lower_cell_origin_s_m'],-12),
                              ('curve',arc,n,0,-12),('curve_shifted',arc,n,.125,-11.875)]:
        np.savez_compressed(out/f'surface_{name}.npz',point_index=surface(sc,nc,data['z'],os_,on_))
    low=np.load(out/'surface_curve.npz',allow_pickle=False)['point_index']
    q,c,gs,gn=grid(arc[low],n[low],data['z'][low],axis.length)
    cfg=json.loads((Path(__file__).parent/'corridor_config.json').read_text());records=[]
    for i in range(len(gs)):
        row,_,_=boundary_row(q[i],c[i],gn,cfg);records.append(dict(section=src['section'],s_center=gs[i],strip_index=i,**row))
    pd.DataFrame(records).to_csv(out/'curved_boundaries.csv',index=False)
    report=dict(arc_length_m=axis.length,raw_points=len(xyz),removed_points=len(removed),
                common_pool_points=len(ids),excluded_endpoint_projections=excluded,
                projection_global_minimum_hessian=minh,maximum_projection_roundtrip_error_m=float(error.max()),
                minimum_coordinate_Jacobian=float(jac.min()),source_sha256=src['sha256'])
    (out/'coordinate_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    from .curve_analysis import main
    main(out)
    return report
