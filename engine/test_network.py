"""Independent numerical-gradient, permutation, max and learning tests."""
import json,time,os
from pathlib import Path
import numpy as np
from network_numpy import Network,Adam,grouped_inputs
rng=np.random.default_rng(123);errors=[]
for hybrid in [False,True]:
    model=Network(hybrid,7,dtype=np.float64,l2=.0001)
    v=rng.normal(size=(2,3,4,6));c=rng.normal(size=(2,3,3));f=rng.normal(size=(2,10));y=rng.normal(size=(2,4))
    loss,grad=model.loss_grad(v,c,f,y)
    for name,w in model.params.items():
        inds=rng.choice(w.size,min(5,w.size),replace=False)
        for j in inds:
            ix=np.unravel_index(j,w.shape);value=w[ix];h=1e-6
            w[ix]=value+h;hi=model.loss(v,c,f,y);w[ix]=value-h;lo=model.loss(v,c,f,y);w[ix]=value
            numerical=(hi-lo)/(2*h);analytic=grad[name][ix]
            error=abs(numerical-analytic)/max(1,abs(numerical),abs(analytic));errors.append(error)
    assert max(errors)<2e-6,max(errors)
# Deterministic metric grouping is invariant to input-row permutation.
p=rng.normal(size=(2,128,3)).astype('float32')*.2
v,c,coverage=grouped_inputs(p);perm=rng.permutation(128);v2,c2,_=grouped_inputs(p[:,perm])
assert np.array_equal(v,v2) and np.array_equal(c,c2)
m=Network(False,42);f=np.zeros((2,10),'float32')
assert np.array_equal(m.predict(v,c,f),m.predict(v2,c2,f))
# The reverse pass must fit a small synthetic supervised problem, not just produce gradients.
v=rng.normal(size=(24,4,8,6)).astype('float32');c=rng.normal(size=(24,4,3)).astype('float32');f=rng.normal(size=(24,10)).astype('float32')
y=np.c_[c.mean((1,2)),v[:,:,:,:3].mean((1,2,3)),f[:,0],f[:,1]].astype('float32')
m=Network(True,42,l2=0);opt=Adam(m.params,lr=.003)
initial=m.loss(v,c,f,y)
for _ in range(180):
    _,g=m.loss_grad(v,c,f,y);opt.step(g)
final=m.loss(v,c,f,y);assert final<initial*.03,(initial,final)
out=dict(maximum_finite_difference_relative_error=max(errors),scalar_gradient_checks=len(errors),permutation_invariance=True,synthetic_loss_initial=initial,synthetic_loss_final=final)
Path(os.environ.get('LPV_TEST_REPORT','network_functional_tests.json')).write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
# Hardware-only benchmark on synthetic inputs; no held-out real targets are examined.
v=rng.normal(size=(128,16,32,6)).astype('float32');c=rng.normal(size=(128,16,3)).astype('float32');f=rng.normal(size=(128,10)).astype('float32');y=rng.normal(size=(128,4)).astype('float32');m=Network(True,42);opt=Adam(m.params)
t=time.perf_counter()
for _ in range(8):_,g=m.loss_grad(v,c,f,y);opt.step(g)
print('synthetic 128-sample training step seconds',(time.perf_counter()-t)/8)
