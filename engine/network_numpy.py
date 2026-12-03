"""Explicit compact local-set / global-set PointNet++-type NumPy regressor.

The architecture is reconstructed, not canonical MSG/SSG and not recovered weights.
Only learned MLP parameters require gradients; deterministic spatial grouping is fixed.
"""
import numpy as np

def grouped_inputs(points,groups=16,neighbors=32,radius=.6):
    points=np.asarray(points)
    allv=[];allc=[];coverage=[]
    for cloud in points:
        order=np.lexsort((cloud[:,2],cloud[:,1],cloud[:,0]));p=cloud[order]
        xy=p[:,:2]*np.array([2.,4.],dtype=p.dtype)
        first=int(np.argmax(np.sum((xy-xy.mean(0))**2,axis=1)))
        chosen=[];distance=np.full(len(p),np.inf);j=first
        for _ in range(groups):
            chosen.append(j);distance=np.minimum(distance,np.sum((xy-xy[j])**2,axis=1));j=int(np.argmax(distance))
        centers=p[chosen];groupids=[]
        for j in chosen:
            d=np.sum((xy-xy[j])**2,axis=1)
            idx=np.argsort(d,kind='stable');idx=idx[d[idx]<=radius**2+1e-9][:neighbors]
            if not len(idx):idx=np.array([j])
            if len(idx)<neighbors:idx=np.r_[idx,np.full(neighbors-len(idx),j)]
            groupids.append(idx)
        groupids=np.array(groupids)
        local=p[groupids]-centers[:,None,:]
        v=np.concatenate([local,np.broadcast_to(centers[:,None,:],local.shape)],axis=-1)
        allv.append(v);allc.append(centers);coverage.append(len(np.unique(groupids))/len(p))
    return np.asarray(allv,dtype=points.dtype),np.asarray(allc,dtype=points.dtype),np.asarray(coverage)

class Network:
    def __init__(self,hybrid=False,seed=42,dtype=np.float32,l2=.0001):
        self.hybrid=hybrid;self.l2=l2;self.params={};self.dtype=dtype
        rng=np.random.default_rng(seed)
        for name,a,b in [('p1',6,16),('p2',16,24),('g1',27,32),('g2',32,48),('h1',58 if hybrid else 48,32),('out',32,4)]:
            self.params[name+'_W']=(rng.standard_normal((a,b))*np.sqrt((1 if name=='out' else 2)/a)).astype(dtype)
            self.params[name+'_b']=np.zeros(b,dtype=dtype)
    def dense(self,x,name,relu=True):
        shape=x.shape;flat=x.reshape(-1,shape[-1]);z=flat@self.params[name+'_W']+self.params[name+'_b']
        return (np.maximum(z,0) if relu else z).reshape(*shape[:-1],z.shape[-1]),(name,flat,z>0 if relu else None,shape)
    def dense_back(self,d,cache,grads):
        name,x,mask,shape=cache;d=d.reshape(-1,d.shape[-1])
        if mask is not None:d=d*mask
        grads[name+'_W']=x.T@d+self.l2*self.params[name+'_W'];grads[name+'_b']=d.sum(0)
        return (d@self.params[name+'_W'].T).reshape(shape)
    def forward(self,v,c,f):
        a,p1=self.dense(v,'p1');a,p2=self.dense(a,'p2')
        B,G,K,C=a.shape;arg1=a.argmax(2);pooled=np.take_along_axis(a,arg1[:,:,None,:],axis=2).squeeze(2)
        a=np.concatenate([pooled,c],axis=-1);a,g1=self.dense(a,'g1');a,g2=self.dense(a,'g2')
        arg2=a.argmax(1);global_=np.take_along_axis(a,arg2[:,None,:],axis=1).squeeze(1)
        h=np.concatenate([global_,f],axis=1) if self.hybrid else global_
        h,h1=self.dense(h,'h1');y,out=self.dense(h,'out',False)
        self.cache=(p1,p2,g1,g2,h1,out,arg1,arg2,(B,G,K,C))
        return y
    def loss_grad(self,v,c,f,y):
        prediction=self.forward(v,c,f);error=prediction-y;grads={}
        p1,p2,g1,g2,h1,out,arg1,arg2,shape=self.cache
        d=2*error/error.size;d=self.dense_back(d,out,grads);d=self.dense_back(d,h1,grads)[:,:48]
        B,G,K,C=shape
        dg=np.zeros((B,G,48),dtype=self.dtype);dg[np.arange(B)[:,None],arg2,np.arange(48)[None,:]]=d
        d=self.dense_back(dg,g2,grads);d=self.dense_back(d,g1,grads)[:,:,:24]
        dp=np.zeros((B*G,K,C),dtype=self.dtype);dp[np.arange(B*G)[:,None],arg1.reshape(B*G,C),np.arange(C)[None,:]]=d.reshape(B*G,C)
        d=self.dense_back(dp.reshape(B,G,K,C),p2,grads);self.dense_back(d,p1,grads)
        penalty=.5*self.l2*sum(float(np.sum(p*p)) for k,p in self.params.items() if k.endswith('_W'))
        return float(np.mean(error*error))+penalty,grads
    def loss(self,v,c,f,y):
        e=self.forward(v,c,f)-y
        return float(np.mean(e*e))+.5*self.l2*sum(float(np.sum(p*p)) for k,p in self.params.items() if k.endswith('_W'))
    def predict(self,v,c,f,batch=128):
        return np.concatenate([self.forward(v[i:i+batch],c[i:i+batch],f[i:i+batch]).copy() for i in range(0,len(v),batch)])
    def save(self,path):
        np.savez_compressed(path,**self.params)
    def load(self,path):
        a=np.load(path)
        for k,p in self.params.items():
            if a[k].shape!=p.shape:
                raise ValueError('Incompatible saved parameter shape: '+k)
            self.params[k]=a[k].astype(self.dtype)

class Adam:
    def __init__(self,params,lr=.001,clip=5.,b1=.9,b2=.999,eps=1e-8):
        self.params=params;self.lr=lr;self.clip=clip;self.b1=b1;self.b2=b2;self.eps=eps;self.t=0
        self.m={k:np.zeros_like(v) for k,v in params.items()};self.v={k:np.zeros_like(v) for k,v in params.items()}
    def step(self,grads):
        norm=np.sqrt(sum(float(np.sum(g.astype('float64')**2)) for g in grads.values()))
        if not np.isfinite(norm):raise FloatingPointError('Non-finite network gradient')
        factor=min(1,self.clip/max(norm,1e-12));self.t+=1
        for k,p in self.params.items():
            g=grads[k]*factor;self.m[k]=self.b1*self.m[k]+(1-self.b1)*g;self.v[k]=self.b2*self.v[k]+(1-self.b2)*(g*g)
            mh=self.m[k]/(1-self.b1**self.t);vh=self.v[k]/(1-self.b2**self.t)
            p-=self.lr*mh/(np.sqrt(vh)+self.eps)
