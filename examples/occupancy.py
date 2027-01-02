"""Occupancy test (simulation). Wall cells (type 1) stay FIXED, so the enclosed places are fixed. Question: among non-wall cells in equally
epithelial surroundings, is type 2 over-represented in enclosed places? Strata are functions of wall-cell positions only, so they use no
information about the labels being tested. Per tissue: O-E and hypergeometric variance; cohort test is a t-test on tissues."""
import os,sys,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from region_bootstrap_k import tissue,ALL; from enclosure import enclosed
from scipy.spatial import cKDTree; from multiprocessing import Pool
def feats(c,pos,A):
    o=np.flatnonzero(c!=1); t=cKDTree(pos); M=t.sparse_distance_matrix(t,120,output_type='coo_matrix').tocsr()[o]; d=M.data; w1=(c==1)[M.indices]; ro=np.repeat(np.arange(len(o)),np.diff(M.indptr)); F=[]
    for h in (12,25,50):
        k=np.exp(-d*d/(2*h*h))*(d>0); F.append(np.bincount(ro,k*w1,len(o))/np.maximum(np.bincount(ro,k,len(o)),1e-9))
    return o,np.array(F).T,np.asarray((A[o]@(c==1).astype(float))/np.maximum(np.asarray(A[o].sum(1)).ravel(),1))
def oe(y,e,s):
    O=E=V=0.
    for k in np.unique(s):
        m=s==k; n=m.sum(); a=e[m].sum(); b=y[m].sum()
        if n>1: O+=(y[m]&e[m]).sum(); E+=a*b/n; V+=a*b*(n-a)*(n-b)/(n*n*(n-1))
    return O-E,V
def q(x,k): return np.searchsorted(np.quantile(x,np.linspace(0,1,k+1)[1:-1]),x)
def near(y,e,F,m=5):   # match each enclosed cell to its m most similar open cells
    F=(F-F.mean(0))/(F.std(0)+1e-9); a=np.flatnonzero(e); b=np.flatnonzero(~e)
    if len(a)==0 or len(b)<m: return 0.,0.
    j=cKDTree(F[b]).query(F[a],m)[1]; p=y[b][j].mean(1); return (y[a]-p).sum(),(p*(1-p)).sum()+.05
def f(a):
    i,k=a; c,g,pos,r=tissue(i,k); cx,A=g[0],g[1]; rr,v,n=enclosed(c==1,cx); en=np.zeros(len(c),bool); en[v]=True
    o,F,con=feats(c,pos,A); y=c[o]==2; e=en[o]; R=[oe(y,e,np.zeros(len(o),int)),oe(y,e,q(F[:,1],10)),oe(y,e,q(F[:,2],4)*10+q(F[:,0],5)),near(y,e,F),near(y,e,F[:,1:]),near(y,e,np.c_[F,con])]
    return [x for z in R for x in z]+[e.sum()]
if __name__=='__main__':
    s0,N=int(sys.argv[1]),int(sys.argv[2]); nm=['unadjusted','density25','density12x50','match3','match2','match3+contact']
    with Pool(os.cpu_count()) as p:
        for k in ALL:
            F=np.array(p.map(f,[(s0+i,k) for i in range(N)],chunksize=4)); print(f'{k:17s} enclosed {F[:,-1].mean():.0f} '+' | '.join(f'{x} z{(F[:,2*j]/np.sqrt(F[:,2*j+1]+1e-9)*(F[:,2*j+1]>0)).mean():+.2f} excess {F[:,2*j].mean():+.2f} t{F[:,2*j].mean()/(F[:,2*j].std(ddof=1)/N**.5):+.1f}' for j,x in enumerate(nm)),flush=True)
