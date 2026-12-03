"""Regression cases for release defects, using artificial observations only."""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from spatial_splits import create
from validate import validate
from prepare import prepare,extract_patch
from io_utils import read_csv


class ReleaseRegressions(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
    def tearDown(self):self.tmp.cleanup()

    def fixture(self):
        root=self.root/'dataset';(root/'inputs').mkdir(parents=True)
        schema=json.loads((ROOT/'feature_schema.json').read_text())
        rows=[];members=[]
        for sec in ('001','002','003'):
            for k in range(50):
                row=dict(patch_id=f'{len(rows)+1:06d}',section=sec,s_start=k*.5,s_end=k*.5+2,s_center=k*.5+1,n_center=0)
                row.update({f:1. for f in schema['model_features']});row.update(Dmean=.01,RD=.02,RA=.01,RW=1.)
                rows.append(row);members.append(np.arange(k*32,k*32+128,dtype='int64'))
        d=pd.DataFrame(rows);d.to_csv(root/'inputs/windows.csv',index=False)
        pid=d.patch_id.to_numpy(dtype=str)
        rng=np.random.default_rng(7)
        for b in (128,512):np.savez_compressed(root/f'inputs/points_{b}.npz',patch_id=pid,points=rng.uniform(-.5,.5,(len(d),b,3)).astype('float32'))
        np.savez_compressed(root/'inputs/source_core_indices.npz',patch_id=pid,section=d.section.to_numpy(dtype=str),
                            offsets=np.arange(len(d)+1)*128,source_point_id=np.concatenate(members))
        (root/'inputs/feature_schema.json').write_text(json.dumps(schema))
        cfg=json.loads((ROOT/'config.json').read_text());cfg['minimum_inner_validation_windows']=2;cfg['minimum_inner_fit_windows']=2
        (root/'config.json').write_text(json.dumps(cfg))
        pd.DataFrame([dict(section=s,s_min=0,s_max=26.5) for s in ('001','002','003')]).to_csv(root/'inputs/section_extents.csv',index=False)
        return root

    def test_numeric_and_zero_padded_identities(self):
        root=self.fixture();create(root,designs=('loso',));validate(root)
        d=read_csv(root/'inputs/windows.csv');self.assertEqual(d.patch_id.iloc[0],'000001');self.assertEqual(d.section.iloc[0],'001')

    def test_fractional_buffers_are_distinct_and_disjoint(self):
        root=self.fixture();create(root,designs=('blocked',),buffers=(0,.5))
        folds=json.loads((root/'splits.json').read_text());self.assertEqual(len(folds),10)
        self.assertEqual(len({f['split_id'] for f in folds}),10);validate(root)

    def test_explicit_bounds_required_and_used(self):
        root=self.fixture();create(root,designs=('blocked',),buffers=(0,))
        a=json.loads((root/'splits.json').read_text())
        (root/'inputs/section_extents.csv').unlink()
        with self.assertRaisesRegex(ValueError,'section_extents'):create(root,designs=('blocked',),buffers=(0,))
        create(root,designs=('blocked',),buffers=(0,),infer_section_extents=True)
        b=json.loads((root/'splits.json').read_text())
        self.assertEqual([f['test'] for f in a],[f['test'] for f in b])
        self.assertTrue(all(f['extent_source']=='inferred_retained_windows' for f in b))

    def test_duplicate_splits_rejected(self):
        root=self.fixture();create(root,designs=('loso',))
        f=json.loads((root/'splits.json').read_text());f.append(f[0]);(root/'splits.json').write_text(json.dumps(f))
        with self.assertRaisesRegex(ValueError,'duplicate split'):validate(root)
        with self.assertRaisesRegex(ValueError,'unique'):create(root,buffers=(0,0))

    def test_duplicate_source_id_rejected(self):
        frame=pd.DataFrame(dict(s=[0.,.1],n=[0.,.1],z=[0.,0.],source_point_id=[1,1]))
        with self.assertRaisesRegex(ValueError,'Duplicate source'):extract_patch(frame,{})

    def test_conflicting_source_elevation_rejected(self):
        s,n=np.meshgrid(np.arange(-.975,1,.05),np.arange(-2.975,3,.05),indexing='ij')
        s,n=s.ravel(),n.ravel();z=.002*s+.004*n-.02*np.exp(-.5*((n-.35)/.25)**2)
        p=pd.DataFrame(dict(s=s,n=n,z=z,source_point_id=np.arange(len(s))))
        p.to_csv(self.root/'a.csv',index=False);p.assign(z=z+.02).to_csv(self.root/'b.csv',index=False)
        pd.DataFrame([dict(patch_id='1',section='01',s_start=0,n_center=0,quality_approved=True,points_file='a.csv'),
                      dict(patch_id='2',section='01',s_start=0,n_center=0,quality_approved=True,points_file='b.csv')]).to_csv(self.root/'manifest.csv',index=False)
        with self.assertRaisesRegex(ValueError,'XYZ positions'):prepare(self.root/'manifest.csv',self.root/'prepared')

    def test_cache_depends_on_grouping_radius(self):
        root=self.fixture();os.environ['LPV_DATASET_ROOT']=str(root);os.environ['LPV_OUTPUT_ROOT']=str(self.root/'models')
        sys.path.insert(0,str(ROOT/'engine'))
        import train_neural
        train_neural.HERE=root;train_neural.R=self.root/'models';train_neural.CACHE=train_neural.R/'geometry_cache'
        v1,_,coverage1=train_neural.cache_geometry(128)
        cfg=json.loads((root/'config.json').read_text());cfg['neural']['radius_m']=.01;(root/'config.json').write_text(json.dumps(cfg))
        v2,_,coverage2=train_neural.cache_geometry(128)
        self.assertFalse(np.array_equal(v1,v2));self.assertFalse(np.array_equal(coverage1,coverage2))


if __name__=='__main__':unittest.main(verbosity=2)
