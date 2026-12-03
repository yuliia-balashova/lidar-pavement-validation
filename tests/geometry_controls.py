"""Known surfaces test the scientific distinctions used by R5."""
import json
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from preprocessing.checks import phase_checks,near_levels,jump_checks,clipped_membership
from preprocessing.geometry import bin_stats
cfg=json.loads((Path(__file__).resolve().parents[1]/'preprocessing/audit_config.json').read_text())
s,n=np.meshgrid(np.arange(-.975,1,.05),np.arange(-1.9875,2,.025));s=s.ravel();n=n.ravel()
z=.01*s-.015*n
rng=np.random.default_rng(207)
for sigma in [.015,.025]:
    noisy=.01*s-.015*n+rng.normal(0,sigma,len(s))
    evidence,_,_=near_levels(s,n,noisy,.01,-.015,cfg)
    assert not evidence['distributed_level_ambiguity']
assert all(r['all_ok'] for r in phase_checks(n,z,cfg))
a,_,_=near_levels(s,n,z,.01,-.015,cfg);assert not a['distributed_level_ambiguity']
# A real simple supported 50 mm edge remains eligible.
z=np.where(n>=0,.05,0.)
assert all(r['all_ok'] for r in phase_checks(n,z,cfg))
q,c=bin_stats(n,z,np.linspace(-2,2,41));j,detail=jump_checks(s,n,z,q[:,1],cfg)
assert j['internal_jump_count']==1 and j['all_jumps_coherent']
a,_,_=near_levels(s,n,z,0,0,cfg);assert not a['distributed_level_ambiguity']
# Two spatially interleaved, supported levels are an ambiguity, even without a profile step.
a,_,_=near_levels(np.r_[s,s+.005],np.r_[n,n],np.r_[np.zeros(len(z)),np.full(len(z),.04)],0,0,cfg)
assert a['distributed_level_ambiguity']
# A large edge exactly on one bin boundary must not pass by that boundary placement alone.
p=phase_checks(n,np.where(n>=0,.2,0.),cfg)
assert p[0]['all_ok'] and not all(r['all_ok'] for r in p if r['primary'])
# A low quantile disturbance confined to one longitudinal strip lacks persistence.
z=np.zeros(len(n));z[(s<-.75)&(n<0)&(n>=-.2)]=-.06
fake=np.zeros(40);fake[18]=-.05
j,detail=jump_checks(s,n,z,fake,cfg);assert not j['all_jumps_coherent']
# Clipping uses no measurements beyond the physical footprint.
out,code,cells=clipped_membership(s,n,np.zeros(len(n)),.5,0,0,cfg)
assert out['exact_compatible_fraction']==1 and abs(sum(r['area_m2'] for r in cells)-8)<1e-10
# Height translation does not alter the operational decisions.
p1=phase_checks(n,np.where(n>=0,.05,0.),cfg);p2=phase_checks(n,np.where(n>=0,.05,0.)+1000,cfg)
assert [r['all_ok'] for r in p1]==[r['all_ok'] for r in p2]
print('PASS: tilted surface; coherent step retained; distributed levels detected; phase-sensitive edge; local quantile disturbance; exact clipping; height translation.')
