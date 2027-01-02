import os,sys,numpy as np; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src')); from enclosure import complex_,enclosed
from scipy.sparse import coo_matrix; from scipy.cluster.vq import kmeans2; from multiprocessing import Pool
def count(c,cx):
    r,v,n=enclosed(c==1,cx); return len(np.unique(r[c[v]==2])) if n else 0
def fitK(c,g,r,K,T=3,beta=.6,it=22,burn=10):
    cx,A,AA,dd=g; n=len(c); O=np.eye(T)[c]; L=(AA@O)/dd[:,None]
    z=kmeans2(L,K,minit='++',seed=int(r.integers(1e9)),iter=15)[1]; post=np.zeros((n,K)); h=r.integers(0,4,n)
    for t in range(it):
        P=np.stack([np.bincount(c[z==k],minlength=T)+1. for k in range(K)]); lp=np.log(P/P.sum(1,keepdims=True)).T[c]
        for q in range(4):
            m=np.flatnonzero(h==q); s=lp[m]+2*beta*(A[m]@np.eye(K)[z]); z[m]=(s+r.gumbel(size=s.shape)).argmax(1)
        if t>=burn: post[np.arange(n),z]+=1
    R=post.argmax(1); P=np.stack([np.bincount(c[R==k],minlength=T)+.5 for k in range(K)]); return R,P/P.sum(1,keepdims=True)
def draw(R,P,r): return (r.random(len(R))[:,None]>np.cumsum(P[R],1)).sum(1).clip(0,2)
def stat(c,g,r,K,M=10):
    R,P=fitK(c,g,r,K); return count(c,g[0])-np.mean([count(draw(R,P,r),g[0]) for _ in range(M)]),R,P
def boot(c,g,r,K,B):
    t,R,Q=stat(c,g,r,K); b=np.array([stat(draw(R,Q,r),g,r,K)[0] for _ in range(B)]); return (1+(b>=t).sum())/(B+1),(t-b.mean())/(b.std()+.5)
def tile(c,g,pos,r,w,B):
    u=count(c,g[0]); b=[]
    for _ in range(B):
        k=np.floor((pos+r.uniform(0,w,2))/w).astype(int); k=k[:,0]*1000+k[:,1]; q=np.lexsort((r.random(len(c)),k)); p=np.argsort(k,kind='stable'); d=c.copy(); d[p]=c[q]; b.append(count(d,g[0]))
    b=np.array(b); return (1+(b>=u).sum())/(B+1),(u-b.mean())/(b.std()+.5)
def tissue(i,kind):
    r=np.random.default_rng(i); n=1500; S=600; pos=r.uniform(0,S,(n,2)); cx=complex_(pos); e=cx[1]
    A=coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr(); AA=(A@A).tocsr(); g=(cx,A,AA,np.maximum(np.asarray(AA.sum(1)).ravel(),1))
    cen=np.array([[x,y] for x in (100,300,500) for y in (100,300,500)])+r.uniform(-25,25,(9,2)); d=np.sqrt(((pos[:,None]-cen[None])**2).sum(2)).min(1); hi,lo=np.array([.1,.8,.1]),np.array([.7,.1,.2])
    if kind=='gradient': w=1/(1+np.exp((d-75)/20)); P=w[:,None]*hi+(1-w)[:,None]*lo
    elif kind=='three regions': P=np.where((d<75)[:,None],hi,np.where((pos[:,0]>S/2)[:,None],np.array([.35,.05,.6]),lo))
    elif kind=='no regions': P=np.tile([.4,.45,.15],(n,1))
    elif kind=='small nests': P=np.where((d<50)[:,None],hi,lo)
    else: P=np.where((d<75)[:,None],hi,lo)
    c=(r.random(n)[:,None]>np.cumsum(P,1)).sum(1).clip(0,2)
    if kind=='clustered within':
        for s in range(25):
            for h in np.array_split(r.permutation(n),6):
                q=np.log(P[h])+.35*np.stack([A[h]@(c==k).astype(float) for k in range(3)],1); q=np.exp(q-q.max(1,keepdims=True)); q/=q.sum(1,keepdims=True); c[h]=(r.random(len(h))[:,None]>np.cumsum(q,1)).sum(1).clip(0,2)
    if kind=='WALLS PLANTED':
        k=0; inn=d<75
        for q in r.permutation(np.flatnonzero((c==2)&inn)):
            ring=A.indices[A.indptr[q]:A.indptr[q+1]]; need=ring[c[ring]!=1]
            if 0<len(need)<=2 and not (c[need]==2).any():
                far=r.choice(np.flatnonzero((c==1)&inn),len(need),replace=False); old=c[need].copy(); c[need]=1; c[far]=old; k+=1
            if k>=8: break
    return c,g,pos,r
ALL=['no regions','nests','small nests','gradient','three regions','clustered within','WALLS PLANTED']
def run(a):
    i,kind=a; c,g,pos,r=tissue(i,kind); return sum([list(x) for x in (boot(c,g,r,2,19),boot(c,g,r,3,19),boot(c,g,r,4,19),tile(c,g,pos,r,200,19),tile(c,g,pos,r,100,19),tile(c,g,pos,r,50,19))],[])
if __name__=='__main__':
    for k in ALL:
        N=40
        with Pool(2) as p: F=np.array(p.map(run,[(i,k) for i in range(N)]))
        print(f'{k:17s} '+' | '.join(f'{nm} {(F[:,2*j]<=.05).mean():.2f} {F[:,2*j+1].mean():+.2f}({F[:,2*j+1].mean()/(F[:,2*j+1].std()/N**.5):.1f})' for j,nm in enumerate(['K2','K3','K4','tile200','tile100','tile50'])),flush=True)
