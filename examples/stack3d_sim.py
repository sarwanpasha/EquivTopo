"""Known 3D tissue -> 5 um serial sections with alignment error -> is the open/sealed call right?"""
import os,sys,numpy as np; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src')); sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from stack3d import *; from section3d import clusters; from section3d_sim import field; from multiprocessing import Pool
L,Z,RHO,RC,DZ=300.,110.,1e-3,5.5,5.
def f(a):
    i,kind=a; r=np.random.default_rng(i); n=int(RHO*L*L*Z); x=r.uniform(0,1,(n,3))*[L,L,Z]
    if kind=='random70': w=r.random(n)<.7
    elif kind=='random88': w=r.random(n)<.88
    elif kind=='nests': g=field(x,r,80,200); w=r.random(n)<np.where(g>np.quantile(g,.4),.93,.05)
    else:                               # solid epithelium with isolated cells: everything off the stroma slab is truly sealed
        g=field(x,r,150,300); w=(g>np.quantile(g,.3))&(r.random(n)>.03)
    lat=((x[:,:2]<20)|(x[:,:2]>L-20)).any(1); s,sz=clusters(x,w,lat,40.); topen=(s==1)&(sz>=20); R=[]
    zs=np.arange(5,Z-4,DZ); J=[np.flatnonzero(abs(x[:,2]-z)<RC) for z in zs]; cell=np.concatenate(J); lay=np.repeat(np.arange(len(zs)),[len(j) for j in J]); base=x[cell,:2]
    for er in (0,3,6,10):
        sh=r.normal(0,er/2**.5,(len(zs),2)); warp=np.zeros_like(base)
        for k in range(len(zs)):
            m=lay==k; q=base[m]; warp[m]=np.c_[field(np.c_[q,np.zeros(len(q))],r,150,400,40),field(np.c_[q,np.zeros(len(q))],r,150,400,40)]*er/2**.5
        xy=base+sh[lay]+warp; bd=((xy<20)|(xy>L-20)).any(1)
        for link in (4,6,8,12):
            I,B=stack_edges(xy,lay,40.,link); enc,op,se,_,_=classify(xy,lay,w[cell],bd,I,B); mid=(lay>=5)&(lay<len(zs)-5)&enc; t=topen[cell]; R.append([mid.sum(),(mid&t).sum(),(mid&op).sum(),(mid&t&op).sum(),(mid&~t&op).sum()])
    return np.array(R)
if __name__=='__main__':
    with Pool(os.cpu_count()) as P:
        for kind in ('random70','random88','nests','isolated'):
            R=sum(P.map(f,[(500+j,kind) for j in range(int(sys.argv[1]))])); print(f'{kind}: section-enclosed {R[0][0]}, truly open {R[0][1]/R[0][0]:.3f}')
            for k,er in enumerate((0,3,6,10)): print(f'   alignment error {er:2d} um: '+' | '.join(f'link {l}: called open {c[2]/c[0]:.2f}, of truly open {c[3]/max(c[1],1):.2f}, of truly closed {c[4]/max(c[0]-c[1],1):.2f}' for l,c in zip((4,6,8,12),R[4*k:4*k+4])),flush=True)
