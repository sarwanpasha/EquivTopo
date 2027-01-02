"""Effect of cell-type errors: fraction of section-enclosed cells called sealed in 3D, true labels versus labels with a share of cells flipped."""
import os,sys,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from section3d_sim import *
def f(a):
    i,kind,p=a; r=np.random.default_rng(i); n=int(RHO*L**3); x=r.uniform(0,L,(n,3)); e=graph(x); b3=((x<B)|(x>L-B)).any(1); g=field(x,r,80,200); w=r.random(n)<(p if kind=='random' else np.where(g>np.quantile(g,1-p),.9,.05)); o=[]
    for er in (0,.02,.05,.1):
        u=w^(r.random(n)<er); s3,z3=clusters(x,u,b3,e=e); v=verdict(s3,z3); c=np.zeros(3)
        for z in np.arange(60,L-59,35):
            k=np.flatnonzero(abs(x[:,2]-z)<TH/2); y=x[k,:2]; s2,_=clusters(y,u[k],((y<B)|(y>L-B)).any(1)); q=k[s2==0]; c+=[len(q),(v[q]=='sealed').sum(),(v[q]=='open').sum()]
        o.append(c)
    return np.array(o)
if __name__=='__main__':
    with Pool(os.cpu_count()) as P:
        for kind,p in (('random',.7),('random',.9),('nests',.6)):
            R=sum(P.map(f,[(7000+j,kind,p) for j in range(12)])); print(f'{kind} p={p}: '+' | '.join(f'error {er:.0%}: sealed {c[1]/c[0]:.3f} open {c[2]/c[0]:.3f} (n={int(c[0])})' for er,c in zip((0,.02,.05,.1),R)),flush=True)
