"""Sensitivity and false openings by link distance, label quality and alignment error. T cells h um above a flat stroma surface:
touching 2-8 (open), one cell between 11-17 (sealed), buried 20-32 (sealed)."""
import os,sys,numpy as np; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src')); import polyp3d as P; from multiprocessing import Pool
def f(a):
    seed,er,amb=a; r=np.random.default_rng(seed); L=700.; Z=100.; n=int(1e-3*L*L*Z); x=r.uniform(0,1,(n,3))*[L,L,Z]; h=x[:,2]-45; t=r.random(n)<.03; w=(h>0)&~t; xy=[];lay=[];c=[]
    for k in range(20): i=np.flatnonzero(abs(x[:,2]-(k+.5)*5)<5.5); xy.append(x[i,:2]+r.normal(0,er/2**.5,2)); lay+=[k]*len(i); c.append(i)
    xy=np.concatenate(xy); lay=np.array(lay); c=np.concatenate(c); W=w[c]; conf=r.random(len(c))>amb; ok=P.inner(xy,lay)&(lay>=4)&(lay<=15); o=[]
    for link in (6,8,10,12,14):
        I=P.stack_edges(xy,lay,40.,link)
        for st in (None,~W&~conf):
            _,q,op=P.run(xy,lay,W,(t&(h>2))[c]&conf,ok,I=I,strict=st,keep=True); hq=h[c[q]]
            for lo,hi in ((2,8),(11,17),(20,32)): m=(hq>lo)&(hq<hi); o+=[m.sum(),op[m].sum()]
    return o
if __name__=='__main__':
    with Pool(os.cpu_count()) as p:
        for er in (4,9):
            for amb in (.3,.5):
                R=np.array(p.map(f,[(s,er,amb) for s in range(6)])).sum(0).reshape(5,2,3,2); print(f'alignment error {er} um, {amb:.0%} uncertain labels')
                for l,b in zip((6,8,10,12,14),R): print(f'   link {l:2d}: '+' || '.join(nm+' touching %.2f  one cell between %.2f  buried %.2f'%tuple(v[:,1]/v[:,0]) for nm,v in zip(('ordinary','strict'),b)),flush=True)
