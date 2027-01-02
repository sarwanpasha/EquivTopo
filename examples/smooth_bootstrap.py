"""Self-calibrated bootstrap with a smooth composition field instead of hard regions.
field: 'soft' = posterior-weighted 3-region composition; 'kern' = Gaussian kernel estimate (bandwidth h um)."""
import sys,os,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from region_bootstrap_k import tissue,count,ALL
from scipy.spatial import cKDTree; from scipy.sparse import csr_matrix; from scipy.cluster.vq import kmeans2
from multiprocessing import Pool
T=3
def soft(c,g,r,K=3,beta=.6,it=22,burn=10):
    cx,A,AA,dd=g; n=len(c); O=np.eye(T)[c]; z=kmeans2((AA@O)/dd[:,None],K,minit='++',seed=int(r.integers(1e9)),iter=15)[1]; h=r.integers(0,4,n); F=np.zeros((n,T)); m0=0
    for t in range(it):
        P=np.stack([np.bincount(c[z==k],minlength=T)+1. for k in range(K)]); P/=P.sum(1,keepdims=True); lp=np.log(P).T[c]
        for q in range(4):
            m=np.flatnonzero(h==q); s=lp[m]+2*beta*(A[m]@np.eye(K)[z]); z[m]=(s+r.gumbel(size=s.shape)).argmax(1)
        if t>=burn: F+=P[z]; m0+=1
    return F/m0
def kernel(pos,h):
    t=cKDTree(pos); M=t.sparse_distance_matrix(t,3*h,output_type='coo_matrix'); w=np.exp(-M.data**2/(2*h*h)); return csr_matrix((w,(M.row,M.col)),shape=M.shape)
def kern(c,W):
    F=W@np.eye(T)[c]+.05; return F/F.sum(1,keepdims=True)
def draw(F,r): return (r.random(len(F))[:,None]>np.cumsum(F,1)).sum(1).clip(0,T-1)
def boot(c,g,r,est,B=19,M=10):
    def st(x):
        F=est(x); return count(x,g[0])-np.mean([count(draw(F,r),g[0]) for _ in range(M)]),F
    t,F=st(c); b=np.array([st(draw(F,r))[0] for _ in range(B)]); return (1+(b>=t).sum())/(B+1),(t-b.mean())/(b.std()+.5)
def f(a):
    i,k=a; c,g,pos,r=tissue(i,k); W=[kernel(pos,h) for h in (20,30,45)]
    return sum([list(boot(c,g,r,e)) for e in [lambda x:soft(x,g,r)]+[lambda x,w=w:kern(x,w) for w in W]],[])
if __name__=='__main__':
    s0,N=int(sys.argv[1]),int(sys.argv[2])
    with Pool(os.cpu_count()) as p:
        for k in ALL:
            F=np.array(p.map(f,[(s0+i,k) for i in range(N)],chunksize=4)); print(f'{k:17s} '+' | '.join(f'{nm} {(F[:,2*j]<=.05).mean():.2f} z{F[:,2*j+1].mean():+.2f} t{F[:,2*j+1].mean()/(F[:,2*j+1].std(ddof=1)/N**.5):+.1f}' for j,nm in enumerate(['soft3','kern20','kern30','kern45'])),flush=True)
