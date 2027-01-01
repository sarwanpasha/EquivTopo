import sys, ctypes as ct, numpy as np; sys.path.insert(0,'src')
from enclosure import complex_, raw
from multiprocessing import Pool
L=ct.CDLL('src/fibre.so'); I=np.ctypeslib.ndpointer(np.int32,flags='C'); D=np.ctypeslib.ndpointer(float,flags='C')
L.fibre.argtypes=[ct.c_int,ct.c_int,I,I,I,ct.c_long,ct.c_uint64,D,ct.c_double]; L.fibre.restype=ct.c_long; L.potts.argtypes=[ct.c_int,ct.c_int,I,I,I,D,ct.c_long,ct.c_uint64]; L.potts.restype=None
def csr(e,n):
    a=np.r_[e[:,0],e[:,1]]; b=np.r_[e[:,1],e[:,0]]; o=np.argsort(a,kind='stable'); return np.r_[0,np.cumsum(np.bincount(a,minlength=n))].astype(np.int32), b[o].astype(np.int32)
def test(pos,cls,K,A,B,M=39,sweeps=400,seed=1):
    """Besag-Clifford parallel test: observed graph and M fibre samples are exchangeable, whatever the mixing"""
    cx=complex_(pos); n=len(cls); p,nb=csr(cx[1],n); E0,C0=raw(cls,K,cx,[A]); st=sweeps*n
    h=cls.astype(np.int32).copy(); acc=L.fibre(n,K,p,nb,h,st,seed*1000+7,pos,0.); fib=[]; shf=[]; r=np.random.default_rng(seed)
    for m in range(M):
        c=h.copy(); L.fibre(n,K,p,nb,c,st,seed*1000+100+m,pos,0.); E,C=raw(c,K,cx,[A]); assert (C==C0).all(); fib.append(E[0,B]); shf.append(raw(r.permutation(cls),K,cx,[A])[0][0,B])
    o=E0[0,B]; q=lambda v:(1+(np.array(v)>=o).sum())/(M+1); return o,q(shf),q(fib),np.mean(fib),np.std(fib),acc/n,(c!=cls).mean()
def sim(a):
    i,plant=a; r=np.random.default_rng(i); n=1500; pos=r.uniform(0,600,(n,2)); cls=r.choice(3,n,p=[.45,.4,.15]).astype(np.int32); cx=complex_(pos); p,nb=csr(cx[1],n)
    J=np.array([[.35,-.1,0],[-.1,.35,.0],[0,.0,.1]]); L.potts(n,3,p,nb,cls,np.ascontiguousarray(J),600*n,i+1)
    if plant:    # close walls of type 1 round type-2 cells, paying with type-1 cells elsewhere
        k=0
        for c in r.permutation(np.flatnonzero(cls==2)):
            ring=nb[p[c]:p[c+1]]; need=ring[cls[ring]!=1]
            if len(need)==0 or len(need)>2 or (cls[need]==2).any(): continue
            far=r.choice(np.flatnonzero(cls==1),len(need),replace=False); cls[need],cls[far]=1,cls[need].copy(); k+=1
            if k>=12: break
    return test(pos,cls,3,1,2,seed=i+1)
if __name__=='__main__':
    for pl in (0,1):
        with Pool(2) as P: R=np.array(P.map(sim,[(i,pl) for i in range(120)]))
        print('planted' if pl else 'pairwise (Potts) tissue','| obs',R[:,0].mean().round(1),'fibre mean',R[:,3].mean().round(1),'sd',R[:,4].mean().round(2),'| reject at 0.05: random shuffle',(R[:,1]<=.05).mean().round(3),' contact-preserving',(R[:,2]<=.05).mean().round(3),'| swaps/cell',R[:,5].mean().round(1),'changed',R[:,6].mean().round(2))
