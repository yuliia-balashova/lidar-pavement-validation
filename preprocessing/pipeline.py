"""Raw LAS -> isolated-return filter -> corridor -> exact-window geometry audit.

All thresholds are fixed before model fitting. Generated survey outputs are local,
potentially sensitive research data; the source distribution contains no survey.
"""
from pathlib import Path
import json
import shutil
import time
import numpy as np
import pandas as pd
from io_utils import read_csv, sha256, fingerprint
from protocol_config import validate_geometry, require_matching_geometry
from .geometry import read_las,road_frame,lower_surface,balanced_points,FEATURES,TARGETS
from .prefilter import neighbourhood_stats,removal_mask
from .raster import grouped_grid
from .corridor import boundary_row,patch_membership,robust_centerline
from .quality import evaluate
from .checks import phase_checks,near_levels,jump_checks,clipped_membership

HERE=Path(__file__).parent


def _configuration():
    configs = [json.loads((HERE/n).read_text()) for n in
               ('geometry_config.json','corridor_config.json','audit_config.json')]
    validate_geometry(configs[0])
    return configs


def process_section(file, section, destination, expected_sha256=None):
    file=Path(file).resolve();out=Path(destination).resolve();section=str(section)
    digest=sha256(file)
    if expected_sha256 and digest!=expected_sha256:
        raise ValueError('Source SHA256 does not match the supplied manifest: '+section)
    qcfg,ccfg,acfg=_configuration()
    source_code={p.name:sha256(p) for p in sorted(HERE.glob('*.py'))}
    source_code['protocol_config.py']=sha256(HERE.parent/'protocol_config.py')
    signature=fingerprint(dict(source_sha256=digest,section=section,configs=[qcfg,ccfg,acfg],code=source_code))
    completion=out/'COMPLETE.json'
    if completion.exists():
        old=json.loads(completion.read_text())
        if old['fingerprint']!=signature:raise ValueError('Section output has different inputs/configuration; use a new destination.')
        for name,value in old['output_sha256'].items():
            if sha256(out/name)!=value:raise ValueError('Section output checksum mismatch: '+name)
        print('Verified section checkpoint',section,flush=True);return old
    out.mkdir(parents=True,exist_ok=False)
    started=time.time();xyz,header=read_las(file);uv,frame=road_frame(xyz)
    s,n=uv.T;z=xyz[:,2]
    lo,hi=np.quantile(s,qcfg['longitudinal_crop_quantiles'])
    s0,s1=float(np.ceil(lo)),float(np.floor(hi-2)+2)
    if s1-s0<2:raise ValueError('Insufficient longitudinal crop extent.')
    crop=(s>=s0)&(s<s1)&(abs(n)<=qcfg['candidate_half_width_m'])
    if not crop.any():raise ValueError('Empty analysis crop.')
    origin=float(s[crop].min())
    stats=neighbourhood_stats(uv,z,qcfg['prefilter']);bad=removal_mask(z,stats,qcfg['prefilter'])
    np.savez_compressed(out/'removed_points.npz',source_point_id=np.flatnonzero(bad))
    sensitivity=[dict(floor_m=v,removed_raw=int(removal_mask(z,stats,qcfg['prefilter'],v).sum()))
                 for v in qcfg['prefilter']['sensitivity_floors_m']]
    pd.DataFrame(sensitivity).to_csv(out/'prefilter_sensitivity.csv',index=False)
    del stats
    ids=np.flatnonzero(crop&~bad)
    ids=ids[lower_surface(s[ids],n[ids],z[ids],.25,.06,origin_s=origin)]
    ids=ids[np.argsort(s[ids],kind='stable')];ls=s[ids]
    pool=np.flatnonzero((s>=s0)&(s<s1)&(abs(n)<24)&~bad)
    pool=pool[lower_surface(s[pool],n[pool],z[pool],.25,.06,origin_s=origin)]
    q,c,gs,gn=grouped_grid(s[pool],n[pool],z[pool],s0,s1)
    boundaries=[]
    for i in range(len(gs)):
        row,_,_=boundary_row(q[i],c[i],gn,ccfg)
        boundaries.append(dict(section=section,s_center=gs[i],strip_index=i,**row))
    bounds=pd.DataFrame(boundaries);bounds.to_csv(out/'boundaries_local.csv',index=False,float_format='%.17g')
    np.savez_compressed(out/'corridor_raster.npz',q=q,count=c,s=gs,n=gn)
    centerline=robust_centerline(gs,bounds.center.where(bounds.known).to_numpy())
    source=dict(section=section,sha256=digest,**header,**frame,s_start=s0,s_last_start=s1-2,
                lower_cell_origin_s_m=origin,raw_PCA_length_m=float(np.ptp(s)),raw_PCA_width_m=float(np.ptp(n)),
                prefilter_removed_raw=int(bad.sum()),low_surface_points=len(ids),centerline_diagnostic=centerline)
    (out/'source_private.json').write_text(json.dumps(source,indent=2)+'\n')
    rows=[];retained=[];profiles=[];detrended=[];members=[];clouds={128:[],512:[]};phases=[];levels=[];jumps=[]
    print('Raw geometry',section,'points',len(xyz),'removed',int(bad.sum()),'lower',len(ids),flush=True)
    for ss in np.arange(s0,s1-2+1e-8,qcfg['stride_m']):
        a,b=np.searchsorted(ls,[ss,ss+2]);longitudinal=ids[a:b]
        for nc in qcfg['lateral_centres_m']:
            guard=longitudinal[(n[longitudinal]>=nc-3)&(n[longitudinal]<nc+3)]
            u,v,zz=s[guard]-ss-1,n[guard]-nc,z[guard]
            qa,profile,det=evaluate(u,v,zz,qcfg,features=True)
            inside,reason,clearance=patch_membership(ss+1,nc,bounds,s0,s1,ccfg['default_inward_margin_m'],ccfg)
            pid=f'{section}_s{ss:.2f}_n{nc:+g}'
            row=dict(patch_id=pid,section=section,s_start=ss,s_end=ss+2,s_center=ss+1,n_center=nc,
                     ROI_inside=inside,ROI_reason=reason,ROI_clearance_m=clearance,**qa)
            row['R3_provisional']=bool(qa['accepted_strict'] and inside)
            row['keep_R5']=False;row['decision']='not_R3_candidate'
            if row['R3_provisional']:
                core=(v>=-2)&(v<2);ci=guard[core];cs,cn,cz=u[core],v[core],zz[core]
                phase=phase_checks(cn,cz,acfg)
                lev,detail,_=near_levels(cs,cn,cz,qa['Ss'],qa['Sn'],acfg)
                jump,jdetail=jump_checks(cs,cn,cz,profile,acfg)
                exact,_,_=clipped_membership(cs,cn,cz,ss+1,nc,s0,acfg)
                primary=[r for r in phase if r['primary']]
                failures=[]
                if not all(r['support_ok'] for r in primary):failures.append('phase_support')
                if not all(r['span_ok'] for r in primary):failures.append('phase_span')
                if not all(r['IQR_ok'] for r in primary):failures.append('phase_IQR')
                if lev['distributed_level_ambiguity']:failures.append('distributed_supported_levels')
                if not jump['all_jumps_coherent']:failures.append('unresolved_profile_jump')
                keep=not failures
                row.update(**lev,**jump,**exact,phase_primary_ok=all(r['all_ok'] for r in primary),
                           phase8_ok=all(r['all_ok'] for r in phase),keep_R5=keep,all_failure_reasons=';'.join(failures),
                           decision=('retain_coherent_transition' if jump['internal_jump_count'] else 'retain_stable_geometry') if keep else 'hold_'+failures[0])
                phases.extend(dict(patch_id=pid,section=section,**r) for r in phase)
                levels.extend(dict(patch_id=pid,section=section,**r) for r in detail)
                jumps.extend(dict(patch_id=pid,section=section,**r) for r in jdetail)
                if keep:
                    retained.append(row.copy());profiles.append(profile);detrended.append(det);members.append(ci)
                    for budget in clouds:clouds[budget].append(balanced_points(cs,cn,cz,budget))
            rows.append(row)
    allrows=pd.DataFrame(rows);kept=pd.DataFrame(retained,columns=allrows.columns)
    allrows.to_csv(out/'window_audit.csv',index=False,float_format='%.17g')
    kept.to_csv(out/'windows.csv',index=False,float_format='%.17g')
    for name,data in [('phase_checks',phases),('near_level_sensitivity',levels),('jump_evidence',jumps)]:
        pd.DataFrame(data).to_csv(out/(name+'.csv'),index=False,float_format='%.17g')
    pid=kept.patch_id.to_numpy(dtype=str)
    np.savez_compressed(out/'profiles_all.npz',patch_id=pid,raw=np.asarray(profiles).reshape(-1,40),
                        detrended=np.asarray(detrended).reshape(-1,40))
    np.savez_compressed(out/'source_core_indices.npz',patch_id=pid,section=kept.section.to_numpy(dtype=str),
                        offsets=np.cumsum([0]+[len(v) for v in members]),
                        source_point_id=np.concatenate(members) if members else np.array([],dtype='int64'))
    for budget,cloud in clouds.items():
        np.savez_compressed(out/f'points_{budget}.npz',patch_id=pid,points=np.asarray(cloud,dtype='float32').reshape(-1,budget,3))
    result=dict(section=section,fingerprint=signature,raw_points=len(xyz),candidate_windows=len(rows),
                R3_candidates=int(allrows.R3_provisional.sum()),retained_windows=len(kept),seconds=time.time()-started,
                configs=dict(geometry=qcfg,corridor=ccfg,exact_window=acfg),code_sha256=source_code,
                output_sha256={p.name:sha256(p) for p in sorted(out.iterdir()) if p.is_file()})
    completion.write_text(json.dumps(result,indent=2)+'\n')
    print('Completed',section,'R3',result['R3_candidates'],'retained',len(kept),flush=True)
    return result


def process_manifest(manifest,destination):
    manifest=Path(manifest).resolve();m=read_csv(manifest)
    if not {'section','file'}.issubset(m) or m.section.isna().any() or m.section.duplicated().any():
        raise ValueError('Raw manifest needs unique nonempty section,file columns.')
    root=Path(destination);root.mkdir(parents=True,exist_ok=True);results=[]
    for r in m.itertuples():
        if not r.section or any(x in r.section for x in ('/','\\','..')):raise ValueError('Unsafe section identifier.')
        expected=getattr(r,'sha256',None)
        results.append(process_section(manifest.parent/r.file,r.section,root/r.section,
                                       expected if isinstance(expected,str) and expected else None))
    return results


def assemble_sections(sections_root,destination):
    root=Path(destination).resolve();dirs=sorted(p.parent for p in Path(sections_root).glob('*/COMPLETE.json'))
    if not dirs:raise ValueError('No completed raw sections found.')
    assembled_geometry=json.loads((HERE.parent/'geometry_config.json').read_text())
    validate_geometry(assembled_geometry)
    rows=[];profiles=[];detrended=[];members=[];clouds={128:[],512:[]};extents=[];provenance=[]
    for p in dirs:
        complete=json.loads((p/'COMPLETE.json').read_text())
        require_matching_geometry(complete['configs']['geometry'],assembled_geometry)
        for name,digest in complete['output_sha256'].items():
            if sha256(p/name)!=digest:raise ValueError('Raw checkpoint changed: '+str(p/name))
        d=read_csv(p/'windows.csv');provenance.append(dict(section=complete['section'],checkpoint_sha256=sha256(p/'COMPLETE.json')))
        if d.empty:continue
        rows.append(d);src=json.loads((p/'source_private.json').read_text())
        extents.append(dict(section=src['section'],s_min=src['s_start'],s_max=src['s_last_start']+2))
        a=np.load(p/'profiles_all.npz',allow_pickle=False);profiles.append(a['raw']);detrended.append(a['detrended'])
        a=np.load(p/'source_core_indices.npz',allow_pickle=False);off,ids=a['offsets'],a['source_point_id']
        members.extend(ids[off[i]:off[i+1]] for i in range(len(d)))
        for budget in clouds:clouds[budget].append(np.load(p/f'points_{budget}.npz',allow_pickle=False)['points'])
    if not rows:raise ValueError('No admissible windows in the processed sections.')
    d=pd.concat(rows,ignore_index=True)
    if d.section.nunique()<3:raise ValueError('At least three retained sections are needed to assemble model folds; raw checkpoints remain available.')
    root.mkdir(parents=True,exist_ok=False);(root/'inputs').mkdir();pid=d.patch_id.to_numpy(dtype=str)
    d.to_csv(root/'inputs/windows.csv',index=False,float_format='%.17g')
    pd.DataFrame(extents).to_csv(root/'inputs/section_extents.csv',index=False,float_format='%.17g')
    np.savez_compressed(root/'inputs/profiles_all.npz',patch_id=pid,raw=np.concatenate(profiles),detrended=np.concatenate(detrended))
    np.savez_compressed(root/'inputs/source_core_indices.npz',patch_id=pid,section=d.section.to_numpy(dtype=str),
                        offsets=np.cumsum([0]+[len(v) for v in members]),source_point_id=np.concatenate(members))
    for budget in clouds:np.savez_compressed(root/f'inputs/points_{budget}.npz',patch_id=pid,points=np.concatenate(clouds[budget]))
    for name in ('geometry_config.json','feature_schema.json'):shutil.copyfile(HERE.parent/name,root/'inputs'/name)
    shutil.copyfile(HERE.parent/'config.json',root/'config.json')
    (root/'RAW_PROVENANCE.json').write_text(json.dumps(provenance,indent=2)+'\n')
    from spatial_splits import create
    from prepare import seal
    create(root);seal(root)
    return root
