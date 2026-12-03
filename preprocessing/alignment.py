"""Exact normal projection and arc-length coordinates for a quadratic alignment."""
import numpy as np
class Alignment:
    def __init__(self,fit,tmin,tmax):
        self.o=fit['origin'];self.scale=fit['scale'];self.c=np.array(fit['coef'],float)
        self.tmin=float(tmin);self.tmax=float(tmax);self.length=float(self.arc(self.tmax))
        self.lookup_t=np.linspace(self.tmin,self.tmax,8193)
        self.lookup_s=self.arc(self.lookup_t)
    def y(self,t):
        u=(np.asarray(t)-self.o)/self.scale
        return self.c[0]+self.c[1]*u+self.c[2]*u*u
    def d1(self,t):return (self.c[1]+2*self.c[2]*(np.asarray(t)-self.o)/self.scale)/self.scale
    def d2(self):return 2*self.c[2]/self.scale**2
    def curvature(self,t):return self.d2()/(1+self.d1(t)**2)**1.5
    def arc(self,t):
        a=self.d2()
        if abs(a)<1e-12:return (np.asarray(t)-self.tmin)*np.sqrt(1+self.d1(self.tmin)**2)
        def primitive(v):
            u=self.d1(v)
            return (u*np.sqrt(1+u*u)+np.arcsinh(u))/(2*a)
        return primitive(t)-primitive(self.tmin)
    def inverse_arc(self,s):
        s=np.asarray(s);t=np.interp(s,self.lookup_s,self.lookup_t)
        for _ in range(4):t=np.clip(t-(self.arc(t)-s)/np.sqrt(1+self.d1(t)**2),self.tmin,self.tmax)
        return t
    def project(self,x,y):
        x=np.asarray(x);y=np.asarray(y);t=np.clip(x,self.tmin,self.tmax)
        # The squared-distance Hessian is convex quadratic in t. Its minimum
        # is at an endpoint or at the zero-slope vertex; checking all three
        # proves uniqueness over the full segment, beyond the Newton path.
        positions=[self.tmin,self.tmax]
        if abs(self.d2())>1e-12:
            vertex=self.o-(self.c[1]/self.scale)/self.d2()
            positions.append(float(np.clip(vertex,self.tmin,self.tmax)))
        minimum_hessian=min(float(np.min(1+self.d1(v)**2+(self.y(v)-y)*self.d2())) for v in positions)
        if minimum_hessian<=0:raise ValueError('Non-convex global projection domain')
        for _ in range(30):
            f=self.y(t);d=self.d1(t)
            h=1+d*d+(f-y)*self.d2()
            minimum_hessian=min(minimum_hessian,float(h.min()))
            if np.any(h<=0):raise ValueError('Non-convex normal projection domain; do not silently use one Newton root')
            new=np.clip(t-((t-x)+(f-y)*d)/h,self.tmin,self.tmax)
            step=float(np.max(abs(new-t)));t=new
            if step<1e-10:break
        d=self.d1(t);norm=np.sqrt(1+d*d)
        n=(-(x-t)*d+(y-self.y(t)))/norm
        tangent_res=((x-t)+(y-self.y(t))*d)/norm
        interior=(t>self.tmin+1e-8)&(t<self.tmax-1e-8)
        if interior.any() and np.max(abs(tangent_res[interior]))>1e-7:raise ValueError('Projection did not converge')
        return self.arc(t),n,t,interior,minimum_hessian
    def xy(self,s,n):
        t=self.inverse_arc(s);d=self.d1(t);norm=np.sqrt(1+d*d)
        return t-n*d/norm,self.y(t)+n/norm
