"""Nests and stroma with independent cells: the contact-preserving test rejects although no wall was built."""
import sys,ctypes as ct,numpy as np; sys.path.insert(0,'src')
from enclosure import complex_; from fibre_test import *
from multiprocessing import Pool
D=np.ctypeslib.ndpointer(float,flags='C'); I=np.ctypeslib.ndpointer(np.int32,flags='C')
def go(a):
    i,n,b,K,het=a; L=lib(); L.potts.argtypes=[ct.c_int,ct.c_int,I,I,I,D,ct.c_long,ct.c_uint64]; L.potts.restype=None
    r=np.random.default_rng(i); S=np.sqrt(n/1500)*600; pos=r.uniform(0,S,(n,2)); pr=[.45,.4,.15] if K==3 else [.4,.08,.2,.17,.15]; cls=r.choice(K,n,p=pr).astype(np.int32)
    e=complex_(pos)[1]; A=np.r_[e[:,0],e[:,1]];B=np.r_[e[:,1],e[:,0]];o=np.argsort(A,kind='stable');p=np.r_[0,np.cumsum(np.bincount(A,minlength=n))].astype(np.int32);nb=B[o].astype(np.int32)
    if het:   # two halves with different couplings: outside the null on purpose
        for side,bb in ((pos[:,0]<S/2,b),(pos[:,0]>=S/2,0.)):
            k=np.flatnonzero(side); e2=complex_(pos[k])[1]; A=np.r_[e2[:,0],e2[:,1]];B=np.r_[e2[:,1],e2[:,0]];o=np.argsort(A,kind='stable'); q=np.r_[0,np.cumsum(np.bincount(A,minlength=len(k)))].astype(np.int32); c=cls[k].copy(); L.potts(len(k),K,q,B[o].astype(np.int32),c,np.eye(K)*bb,400*len(k),i+1); cls[k]=c
    else: L.potts(n,K,p,nb,cls,np.eye(K)*b,400*n,i+1)
    f=fibre_z(pos,cls,K,[0],39,300,i+1); return f['Zf'][0][1:],f['Zs'][0][1:],f['changed']
def g3(a):
    i,plant=a; r=np.random.default_rng(i); n=1500; S=600; pos=r.uniform(0,S,(n,2)); cen=np.array([[x,y] for x in (100,300,500) for y in (100,300,500)])+r.uniform(-25,25,(9,2))
    inn=(((pos[:,None]-cen[None])**2).sum(2)<75**2).any(1); cls=np.where(inn,r.choice(3,n,p=[.1,.8,.1]),r.choice(3,n,p=[.7,.1,.2])).astype(np.int32)   # independent cells, composition differs by region
    if plant:
        e=complex_(pos)[1]; A=np.r_[e[:,0],e[:,1]];B=np.r_[e[:,1],e[:,0]];o=np.argsort(A,kind='stable');p=np.r_[0,np.cumsum(np.bincount(A,minlength=n))];nb=B[o]; k=0
        for c in r.permutation(np.flatnonzero((cls==2)&inn)):
            ring=nb[p[c]:p[c+1]]; need=ring[cls[ring]!=1]
            if 0<len(need)<=2 and not (cls[need]==2).any():
                far=r.choice(np.flatnonzero((cls==1)&inn),len(need),replace=False); old=cls[need].copy(); cls[need]=1; cls[far]=old; k+=1
            if k>=8: break
    return [fibre_z(pos,cls,3,[1],39,300,i+1,40.,md,tol)['Zf'][0][2] for md,tol in ((0.,None),(60.,.05),(60.,.02),(40.,.05))]
if __name__=='__main__':
    lib()
    for pl in (0,1):
        with Pool(2) as P: F=np.stack(P.map(g3,[(i,pl) for i in range(60)]))
        print('true enclosures planted' if pl else 'small nests, none planted','| plain / matched 60um 5% / 60um 2% / 40um 5%: mean z',F.mean(0).round(2),'t',(F.mean(0)/(F.std(0)/60**.5)).round(1),flush=True)
