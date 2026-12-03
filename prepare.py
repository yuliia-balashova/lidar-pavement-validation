"""Prepare the model-stage schema from externally approved local patch CSVs.

Corridor identification and the admissibility audit are survey-specific and must be applied before this step.
"""
from pathlib import Path
from io_utils import read_csv
from protocol_config import validate_geometry
import sys,json,hashlib
import numpy as np,pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parent/'engine'))
from reference_geometry import bin_stats,detrend,target_from_detrended,morphology,balanced_points,guard_diagnostics

SOFT=Path(__file__).resolve().parent
def seal(root):
    root=Path(root);names=['config.json','splits.json',*[str(p.relative_to(root)) for p in sorted((root/'inputs').glob('*')) if p.is_file()]]
    manifest={n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in names}
    (root/'PROTOCOL_FREEZE.json').write_text(json.dumps({'scope':'portable model-stage inputs, not external preregistration','sha256':manifest},indent=2)+'\n')

def extract_patch(p,cfg):
    if not {'s','n','z','source_point_id'}.issubset(p):raise ValueError('Patch CSV requires s,n,z,source_point_id.')
    if p.source_point_id.duplicated().any():raise ValueError('Duplicate source IDs inside a window.')
    validate_geometry(cfg)
    a=p[['s','n','z']].to_numpy(float)
    if not np.isfinite(a).all():raise ValueError('Non-finite patch points.')
    if (abs(p.s)>1+1e-8).any() or (abs(p.n)>3+1e-8).any():raise ValueError('Expected local 2m longitudinal core and 1m guards on each transverse side.')
    core=p[(p.n>=-2)&(p.n<2)].copy()
    if len(core)<128:raise ValueError('Insufficient core points.')
    for l,r in [(-3,-2),(2,3)]:
        v,j,s=guard_diagnostics(p.n.to_numpy(),p.z.to_numpy(),l,r,cfg)
        if v<.8 or j>.04 or s>.12:raise ValueError('Guard diagnostics failed.')
    q,c=bin_stats(core.n.to_numpy(),core.z.to_numpy(),np.linspace(-2,2,41));valid=c>0
    if valid.mean()<.95:raise ValueError('Insufficient profile support.')
    raw=np.interp(np.arange(40),np.flatnonzero(valid),q[valid,1]);raw=raw-np.median(raw)
    result=target_from_detrended(detrend(raw,cfg),cfg)
    if result is None or result['boundary'] or not .25<=result['RW']<=2.5:raise ValueError('No accepted interior component.')
    features=morphology(core.s.to_numpy(),core.n.to_numpy(),core.z.to_numpy())
    points={b:balanced_points(core.s.to_numpy(),core.n.to_numpy(),core.z.to_numpy(),b) for b in [128,512]}
    return result,features,points,raw,core.source_point_id.to_numpy(dtype='int64')

def prepare(manifest,destination):
    manifest=Path(manifest).resolve();root=Path(destination);root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir()
    m=read_csv(manifest,dtype={'patch_id':str,'section':str});required={'patch_id','section','s_start','n_center','points_file','quality_approved'}
    if not required.issubset(m):raise ValueError('Missing window-manifest columns.')
    if m.patch_id.isna().any() or m.patch_id.duplicated().any() or m.section.isna().any():raise ValueError('Invalid patch/section identities.')
    if not m.quality_approved.astype(str).str.lower().isin(['true','1']).all():raise ValueError('Every patch must have upstream quality approval; this adapter does not certify pavement/corridor membership.')
    cfg=json.loads((SOFT/'geometry_config.json').read_text());schema=json.loads((SOFT/'feature_schema.json').read_text());rows=[];clouds={128:[],512:[]};profiles=[];members=[];xy_observations={}
    for r in m.itertuples():
        p=read_csv(manifest.parent/r.points_file)
        if not {'s','n','z','source_point_id'}.issubset(p):raise ValueError('Patch CSV requires s,n,z,source_point_id.')
        if p.source_point_id.duplicated().any():raise ValueError('Duplicate source IDs inside a window.')
        if p.source_point_id.isna().any() or not np.equal(p.source_point_id,p.source_point_id.astype('int64')).all():raise ValueError('Source observation IDs must be integer and non-missing.')
        for point in p.itertuples():
            key=(r.section,int(point.source_point_id));xy=np.array([point.s+r.s_start+1,point.n+r.n_center,point.z+getattr(r,'z_offset',0.)])
            if key in xy_observations and not np.allclose(xy,xy_observations[key],atol=1e-7,rtol=0):raise ValueError('One source ID has incompatible within-section XYZ positions; declare z_offset if using window-local heights.')
            xy_observations[key]=xy
        result,features,points,raw,member=extract_patch(p,cfg)
        rows.append({'patch_id':r.patch_id,'section':r.section,'s_start':r.s_start,'s_end':r.s_start+2,'s_center':r.s_start+1,'n_center':r.n_center,'point_count':len(member),**dict(zip(schema['model_features'],features)),**{k:v for k,v in result.items() if k in schema['targets']+['RD_A','RD_B','RA_A','RA_B']}})
        profiles.append(raw);members.append(member)
        for b in clouds:clouds[b].append(points[b])
    d=pd.DataFrame(rows);d.to_csv(root/'inputs/windows.csv',index=False,float_format='%.17g');pid=d.patch_id.to_numpy(dtype=str)
    for b in clouds:np.savez_compressed(root/f'inputs/points_{b}.npz',patch_id=pid,points=np.array(clouds[b]))
    np.savez_compressed(root/'inputs/profiles_all.npz',patch_id=pid,raw=np.array(profiles),detrended=np.array([detrend(p,cfg) for p in profiles]))
    np.savez_compressed(root/'inputs/source_core_indices.npz',patch_id=pid,section=d.section.to_numpy(dtype=str),offsets=np.cumsum([0]+list(map(len,members))),source_point_id=np.concatenate(members))
    for name in ['feature_schema.json','geometry_config.json']:(root/'inputs'/name).write_text((SOFT/name).read_text())
    config=json.loads((SOFT/'config.json').read_text());config['stage']='prepared from externally approved windows'
    (root/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    if {'section_s_min','section_s_max'}.issubset(m):
        ext=m[['section','section_s_min','section_s_max']].drop_duplicates()
        if ext.section.duplicated().any():raise ValueError('Inconsistent section extents in manifest.')
        ext.rename(columns={'section_s_min':'s_min','section_s_max':'s_max'}).to_csv(root/'inputs/section_extents.csv',index=False,float_format='%.17g')
    if m.section.nunique()<3:raise ValueError('At least three independently defined sections are required.')
    from spatial_splits import create
    create(root,designs=('loso',));seal(root)
    (root/'PREPARATION_SCOPE.json').write_text(json.dumps({'input':'externally approved local patches','full_admissibility_audit':False,'checks':'finite data, local bounds, guard support/jump/slope, profile support, component interior/width, unique source IDs per window and cross-window XYZ consistency','not_checked':'raw-return isolation, full corridor reconstruction, multi-phase/separated-level/jump audit or material/lane identity'},indent=2)+'\n')
    return root
