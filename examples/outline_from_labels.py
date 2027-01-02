"""Worst case for independence: the outline itself is derived from the epithelial cells (simulation only).
Each cell owns its nearest pixels (5 um grid); epithelial territory is closed by R um, then holes and islands below a minimum area are removed.
Labels are then exchanged within bands of signed distance to this derived outline. 'refit' repeats outline + test on shuffled copies."""
import os,sys,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from region_bootstrap_k import tissue,count,ALL
from outline_strata import EDGES,depth
from scipy.spatial import cKDTree; from scipy import ndimage as nd
from multiprocessing import Pool
P=5.; X=np.stack(np.meshgrid(np.arange(0,600,P)+P/2,np.arange(0,600,P)+P/2,indexing='ij'),-1).reshape(-1,2)
def drop(m,a):
    l,n=nd.label(m); s=np.bincount(l.ravel()); k=s>=a/P**2; k[0]=False; return k[l]
def outline(c,own,R,amin=3000.):
    m=np.pad((c==1)[own].reshape(120,120),8,mode='edge')
    f=nd.gaussian_filter(m.astype(float),R/P)>.5
    f=~drop(~f,amin); f=drop(f,amin); return (nd.distance_transform_edt(~f)-nd.distance_transform_edt(f))[8:-8,8:-8]*P
def at(D,pos): i=np.minimum((pos/P).astype(int),119); return D[i[:,0],i[:,1]]
def perm(c,s,r):
    d=c.copy(); q=np.argsort(s,kind='stable'); d[q]=c[np.lexsort((r.random(len(c)),s))]; return d
def stat(c,g,pos,own,R,r,M):
    s=np.digitize(at(outline(c,own,R),pos),EDGES); return count(c,g[0])-np.mean([count(perm(c,s,r),g[0]) for _ in range(M)]),s
def f(a):
    i,k=a; c,g,pos,r=tissue(i,k); own=cKDTree(pos).query(X)[1]; d=depth(i,k); o=[]
    for R in (10,15,25):
        D=at(outline(c,own,R),pos); s=np.digitize(D,EDGES); u=count(c,g[0]); b=np.array([count(perm(c,s,r),g[0]) for _ in range(39)]); o+=[(1+(b>=u).sum())/40,(u-b.mean())/(b.std()+.5)]
        t,s=stat(c,g,pos,own,R,r,10); b=np.array([stat(perm(c,s,r),g,pos,own,R,r,10)[0] for _ in range(39)]); o+=[(1+(b>=t).sum())/40,(t-b.mean())/(b.std()+.5)]
        o+=[np.median(np.abs(D-d)[np.abs(d)<20]),0]
    return o
if __name__=='__main__':
    s0,N=int(sys.argv[1]),int(sys.argv[2])
    with Pool(os.cpu_count()) as p:
        for k in ALL:
            F=np.array(p.map(f,[(s0+i,k) for i in range(N)],chunksize=4)); z=lambda j:f'{(F[:,j]<=.05).mean():.3f} z{F[:,j+1].mean():+.2f} t{F[:,j+1].mean()/(F[:,j+1].std(ddof=1)/N**.5):+.1f}'
            print(f'{k:17s} '+' | '.join(f'R{R}: bands {z(6*j)}; refit {z(6*j+2)}; err {F[:,6*j+4].mean():.0f}um' for j,R in enumerate((10,15,25))),flush=True)
