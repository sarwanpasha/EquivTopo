"""Calibrating the circularity: fit regions to the labels, measure excess enclosure, then repeat the WHOLE procedure (including the fit) on tissues simulated from the fitted model."""
import sys,numpy as np; sys.path.insert(0,'src'); from enclosure import complex_,enclosed
from scipy.sparse import coo_matrix; from multiprocessing import Pool
def count(c,cx):
    r,v,n=enclosed(c==1,cx); return len(np.unique(r[c[v]==2])) if n else 0
def fit(c,A,AA,dd,r,beta=.5,it=25,burn=10,K=3):
    n=len(c); f=(AA@(c==1).astype(float))/dd; z=(f>.45).astype(float); post=np.zeros(n); h=r.integers(0,4,n)
    for t in range(it):
        lp=np.stack([np.bincount(c,weights=(z==k)*1.,minlength=K)+1. for k in (0,1)]); lp=np.log(lp/lp.sum(1,keepdims=True)); u=lp[1][c]-lp[0][c]
        for q in range(4): m=h==q; s=u+beta*(A@(2*z-1)); z[m]=r.random(m.sum())<1/(1+np.exp(-np.clip(s[m],-30,30)))
        if t>=burn: post+=z/(it-burn)
    R=(post>.5).astype(int); P=np.stack([np.bincount(c[R==k],minlength=K)+.5 for k in (0,1)]); return R,P/P.sum(1,keepdims=True)
def draw(R,P,r): return (r.random(len(R))[:,None]>np.cumsum(P[R],1)).sum(1).clip(0,2)
def stat(c,g,r,M=12):
    R,P=fit(c,*g[1:],r); return count(c,g[0])-np.mean([count(draw(R,P,r),g[0]) for _ in range(M)]),R,P
def one(a):
    i,plant,rad,B=a; r=np.random.default_rng(i); n=1500; S=600; pos=r.uniform(0,S,(n,2)); cen=np.array([[x,y] for x in (100,300,500) for y in (100,300,500)])+r.uniform(-25,25,(9,2))
    inn=(((pos[:,None]-cen[None])**2).sum(2)<rad**2).any(1); c=np.where(inn,r.choice(3,n,p=[.1,.8,.1]),r.choice(3,n,p=[.7,.1,.2])); cx=complex_(pos); e=cx[1]
    A=coo_matrix((np.ones(2*len(e)),(np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]])),shape=(n,n)).tocsr(); AA=(A@A).tocsr(); g=(cx,A,AA,np.maximum(np.asarray(AA.sum(1)).ravel(),1))
    if plant:
        nb=[A.indices[A.indptr[j]:A.indptr[j+1]] for j in range(n)]; k=0
        for q in r.permutation(np.flatnonzero((c==2)&inn)):
            ring=nb[q]; need=ring[c[ring]!=1]
            if 0<len(need)<=2 and not (c[need]==2).any():
                far=r.choice(np.flatnonzero((c==1)&inn),len(need),replace=False); old=c[need].copy(); c[need]=1; c[far]=old; k+=1
            if k>=8: break
    t,R,P=stat(c,g,r); b=np.array([stat(draw(R,P,r),g,r)[0] for _ in range(B)]); pn=np.mean([count(draw(R,P,r),cx)>=count(c,cx) for _ in range(B)])
    return t,(1+(b>=t).sum())/(B+1),(t-b.mean())/(b.std()+1e-9),pn,max((R==inn).mean(),(R!=inn).mean())
if __name__=='__main__':
    for pl,rad in ((0,75),(1,75),(0,50)):
        with Pool(2) as p: F=np.array(p.map(one,[(i,pl,rad,19) for i in range(60)]))
        print('planted' if pl else 'none   ','radius',rad,'| reject 5%: fitted regions only',(F[:,3]<=.05).mean().round(2),' full-procedure bootstrap',(F[:,1]<=.05).mean().round(2),'| bootstrap z',F[:,2].mean().round(2),'t',(F[:,2].mean()/(F[:,2].std()/60**.5)).round(1),'region acc',F[:,4].mean().round(2),flush=True)
