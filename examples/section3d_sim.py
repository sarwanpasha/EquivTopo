"""Random and structured 3D tissues: how often is a cell that looks enclosed on a section truly enclosed in 3D?"""
import os,sys,numpy as np; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src'))
from section3d import *; from multiprocessing import Pool
L,RHO,TH,B=260.,1e-3,10.,20.
def field(x,r,lo,hi,m=150):
    k=r.normal(size=(m,3)); k*=(2*np.pi/r.uniform(lo,hi,m)/np.linalg.norm(k,axis=1))[:,None]; return np.cos(x@k.T+r.uniform(0,6.283,m)).sum(1)*np.sqrt(2/m)
def f(a):
    i,kind,p=a; r=np.random.default_rng(i); n=int(RHO*L**3); x=r.uniform(0,L,(n,3))
    if kind=='random': w=r.random(n)<p
    else:                                    # nests: p of tissue volume is nest (90% wall), remainder 5% wall
        g=field(x,r,80,200); w=r.random(n)<np.where(g>np.quantile(g,1-p),.9,.05)
    b3=((x<B)|(x>L-B)).any(1); s3,z3=clusters(x,w,b3); v=verdict(s3,z3); o=np.zeros(5)
    for z in np.arange(60,L-59,35):
        k=np.flatnonzero(abs(x[:,2]-z)<TH/2); y=x[k,:2]; s2,_=clusters(y,w[k],((y<B)|(y>L-B)).any(1)); q=k[s2==0]; o+=[(s2>=0).sum(),len(q),(v[q]=='sealed').sum(),(v[q]=='open').sum(),(v[q]=='undetermined').sum()]
    return np.r_[o,w.mean()]
if __name__=='__main__':
    N=int(sys.argv[1])
    with Pool(os.cpu_count()) as P:
        for kind,ps in (('random',(.3,.4,.5,.6,.7,.8,.85,.9,.95)),('nests',(.2,.4,.6,.8))):
            for p in ps:
                R=np.array(P.map(f,[(1000*j+int(p*100),kind,p) for j in range(N)])); o=R[:,:5].sum(0); print(f'{kind:7s} p={p:.2f} wall {R[:,5].mean():.2f} | non-wall cells that look enclosed in 2D {o[1]/o[0]:.3f} | of these: sealed in 3D {o[2]/max(o[1],1):.3f}, open {o[3]/max(o[1],1):.3f}, undetermined {o[4]/max(o[1],1):.3f} (n={int(o[1])})',flush=True)
