"""Positive control: an epithelial sheet lying flat on stroma. T cells h um above the interface look enclosed on sections above it, and touch stroma
directly (h < 8) or are buried (h > 20)."""
import os,sys,numpy as np,pandas as pd; sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','src')); import polyp3d as P
for name,lo,hi in (('touching stroma (open)',2,8),('buried (sealed)',20,32)):
    r=np.random.default_rng(1); L=900.; Z=100.; n=int(1e-3*L*L*Z); x=r.uniform(0,1,(n,3))*[L,L,Z]; h=x[:,2]-45; t=np.where(h>0,'Stem','Pericytes').astype(object); t[(h>lo)&(h<hi)&(r.random(n)<.04)]='CD8+'; D=[]
    for k in range(3,23):
        s=(k-2.5)*5; i=np.flatnonzero(abs(x[:,2]-s)<5.5); sh=r.normal(0,5,2); d=pd.DataFrame(dict(x_align=x[i,0]+sh[0],y_align=x[i,1]+sh[1],layer=k,cell_type=t[i],nCount_RNA=np.where(r.random(len(i))<.3,5,40))); d['predicted.CellType.score']=np.where(r.random(len(i))<.3,.3,.9); D.append(d)
    print('##',name); print('\n'.join(P.block((pd.concat(D),(3,22),'synthetic')).split('\n')[:5]))
