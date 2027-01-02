import os,sys,numpy as np; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from region_bootstrap_k import tissue,boot,ALL
from multiprocessing import Pool
def f(a):
    i,k=a; c,g,pos,r=tissue(10000+i,k); return boot(c,g,r,3,19)
if __name__=='__main__':
    import os
    N=200
    with Pool(os.cpu_count()) as p:
        for k in ALL:
            F=np.array(p.map(f,[(i,k) for i in range(N)],chunksize=4)); rj=(F[:,0]<=.05).mean(); z=F[:,1]
            print(f'{k:17s} reject {rj:.3f} (se {(rj*(1-rj)/N)**.5:.3f})  z {z.mean():+.2f} t {z.mean()/(z.std(ddof=1)/N**.5):+.1f}',flush=True)
