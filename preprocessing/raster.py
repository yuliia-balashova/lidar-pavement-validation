"""Local lower-surface raster; no material or lane classification."""
import numpy as np

def grouped_grid(s,n,z,s0,s1,ds=2.,dn=.25):
    ns=int(np.ceil((s1-s0)/ds));nn=int(48/dn)
    si=np.floor((s-s0)/ds).astype(int);ni=np.floor((n+24)/dn).astype(int)
    good=(si>=0)&(si<ns)&(ni>=0)&(ni<nn)
    ids=si[good]*nn+ni[good];zz=z[good]
    order=np.argsort(ids,kind='stable');ids=ids[order];zz=zz[order]
    unique,first,counts=np.unique(ids,return_index=True,return_counts=True)
    q=np.full((ns*nn,5),np.nan);count=np.zeros(ns*nn,int)
    for key,start,num in zip(unique,first,counts):
        q[key]=np.quantile(zz[start:start+num],[.1,.2,.25,.75,.9]);count[key]=num
    return q.reshape(ns,nn,5),count.reshape(ns,nn),s0+(np.arange(ns)+.5)*ds,-24+(np.arange(nn)+.5)*dn
