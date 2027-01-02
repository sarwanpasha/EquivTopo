"""Occupancy test with caliper matching: enclosed cells without a sufficiently similar open cell are dropped, not extrapolated."""
import os,sys,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from occupancy import tissue,enclosed,feats,near,ALL; from scipy.spatial import cKDTree; from multiprocessing import Pool
def cal(y,e,F,c,m=5):
    F=F/F.std(0).clip(1e-9); a=np.flatnonzero(e); b=np.flatnonzero(~e)
    if len(a)==0 or len(b)<m: return 0.,0
    d,j=cKDTree(F[b]).query(F[a],m,distance_upper_bound=c); ok=np.isfinite(d); use=ok.any(1)
    if not use.any(): return 0.,0
    Y=np.append(y[b],0).astype(float)[j]; p=(Y*ok).sum(1)[use]/ok.sum(1)[use]; return (y[a][use]-p).sum(),use.sum()
def f(a):
    i,k=a; c,g,pos,r=tissue(i,k); cx,A=g[0],g[1]; _,v,n=enclosed(c==1,cx); en=np.zeros(len(c),bool); en[v]=True
    o,F,con=feats(c,pos,A); y=c[o]==2; e=en[o]; G=np.c_[F,con]; deg=np.asarray(A[o].sum(1)).ravel()*(1-con)
    return [x for z in (near(y,e,G),cal(y,e,G,.5),cal(y,e,G,.25),cal(y,e,np.c_[F[:,1:],deg],.25)) for x in z]
if __name__=='__main__':
    s0,N=int(sys.argv[1]),int(sys.argv[2]); nm=['match3+contact','caliper.5','caliper.25','caliper.25 open-neighbour count']
    with Pool(os.cpu_count()) as p:
        for k in ALL:
            F=np.array(p.map(f,[(s0+i,k) for i in range(N)],chunksize=4)); print(f'{k:17s} '+' | '.join(f'{x}: excess {F[:,2*j].mean():+.2f} t{F[:,2*j].mean()/(F[:,2*j].std(ddof=1)/N**.5):+.1f}'+(f' used {F[:,2*j+1].mean():.0f}' if j else '') for j,x in enumerate(nm)),flush=True)
