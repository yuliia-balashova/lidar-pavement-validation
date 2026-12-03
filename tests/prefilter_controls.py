import json
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from preprocessing.prefilter import neighbourhood_stats,removal_mask

def run():
    cfg=json.loads((Path(__file__).resolve().parents[1]/'preprocessing/geometry_config.json').read_text())['prefilter']
    a=np.arange(-.99,1,.03);x,y=np.meshgrid(a,a);xy=np.c_[x.ravel(),y.ravel()]
    z=.02*xy[:,0]+.01*xy[:,1]
    clean=removal_mask(z,neighbourhood_stats(xy,z,cfg),cfg);assert clean.sum()==0
    zz=z.copy();center=np.argmin(np.sum(xy*xy,axis=1));zz[center]-=.25
    flag=removal_mask(zz,neighbourhood_stats(xy,zz,cfg),cfg)
    assert flag[center] and flag.sum()==1
    # A compact, well-supported lower surface and a step are not isolated returns.
    bowl=z-.08*np.exp(-np.sum(xy**2,axis=1)/(2*.15**2))
    assert removal_mask(bowl,neighbourhood_stats(xy,bowl,cfg),cfg).sum()==0
    step=z-.08*(xy[:,0]>0)
    assert removal_mask(step,neighbourhood_stats(xy,step,cfg),cfg).sum()==0
    # Positive spikes are outside this one-sided filter's removal rule.
    high=z.copy();high[center]+=.25
    assert not removal_mask(high,neighbourhood_stats(xy,high,cfg),cfg)[center]
    # Secondary surface support may lie outside the nearest-32 XY list.
    extra=np.array([[0.,0.],[.25,0.],[-.25,0.],[0.,.25]])
    xx=np.vstack([xy,extra]);heights=np.r_[z,np.repeat(-.1,4)]
    stats=neighbourhood_stats(xx,heights,cfg)
    assert stats['compatible_knn_count'][-4]==0
    assert stats['compatible_count'][-4]>=3
    assert not removal_mask(heights,stats,cfg)[-4:].any()
    # Absolute map offset must not affect the operational flags.
    translated=removal_mask(zz+70,neighbourhood_stats(xy+[5379000,6651000],zz+70,cfg),cfg)
    assert np.array_equal(translated,flag)
    print('PASS: plane; isolated low return; well-supported bowl; step; minority-surface support over full radius; one-sided rule; translation invariance.')

if __name__=='__main__':run()
