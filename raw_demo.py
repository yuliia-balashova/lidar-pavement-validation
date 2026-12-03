"""Exercise the raw-LAS geometry path on artificial continuous surfaces.

These generated surfaces are software controls, not field observations or
evidence of defect-detection accuracy. No fitted study models are needed.
"""
from pathlib import Path
import argparse
import json
import struct
import numpy as np
import pandas as pd
from preprocessing.pipeline import process_manifest,assemble_sections
from validate import validate


def write_artificial_las(path,xyz):
    scale=np.array([1e-6]*3);raw=np.rint(np.asarray(xyz)/scale).astype('<i4');record_length=26
    header=bytearray(227);header[:4]=b'LASF';header[24:26]=bytes([1,2])
    struct.pack_into('<H',header,94,227);struct.pack_into('<I',header,96,227);header[104]=2
    struct.pack_into('<H',header,105,record_length);struct.pack_into('<I',header,107,len(xyz))
    struct.pack_into('<5I',header,111,len(xyz),0,0,0,0);struct.pack_into('<3d',header,131,*scale)
    struct.pack_into('<3d',header,155,0,0,0)
    decoded=raw*scale;bounds=[v for j in range(3) for v in (decoded[:,j].max(),decoded[:,j].min())]
    struct.pack_into('<6d',header,179,*bounds)
    dtype=np.dtype({'names':['X','Y','Z','returns'],'formats':['<i4']*3+['u1'],
                    'offsets':[0,4,8,14],'itemsize':record_length})
    points=np.zeros(len(xyz),dtype=dtype)
    for j,k in enumerate(('X','Y','Z')):points[k]=raw[:,j]
    points['returns']=9
    with Path(path).open('wb') as stream:stream.write(header);stream.write(points.tobytes())


def demo(output,sections=5,length=60.):
    out=Path(output).resolve();out.mkdir(parents=True,exist_ok=False);raw=out/'artificial_las';raw.mkdir()
    rows=[]
    for i in range(sections):
        s,n=np.meshgrid(np.arange(0,length,.08),np.arange(-9,9,.025),indexing='ij');s,n=s.ravel(),n.ravel()
        amplitude=.014+.003*np.sin(s/8+i);centre=.2+.1*np.sin(s/12+i)
        z=100+.002*s+.003*n-amplitude*np.exp(-.5*((n-centre)/.27)**2)
        name=f'artificial_{i+1:02d}.las';write_artificial_las(raw/name,np.c_[s,n,z])
        rows.append(dict(section=f'ART{i+1:02d}',file=name))
    pd.DataFrame(rows).to_csv(raw/'manifest.csv',index=False)
    report=process_manifest(raw/'manifest.csv',out/'sections')
    dataset=assemble_sections(out/'sections',out/'dataset');validate(dataset)
    summary=dict(purpose='artificial raw-LAS software integration control',sections=len(report),
                 retained_windows=sum(r['retained_windows'] for r in report),
                 dataset=str(dataset),full_raw_geometry_executed=True,field_validation=False)
    (out/'RAW_DEMO_REPORT.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();demo(a.output)
