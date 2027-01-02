"""Cell types, units and geometry of the new 3D tables. Computes NO enclosure and no adjacency between types."""
import sys,numpy as np,pandas as pd; from scipy.spatial import cKDTree
D=sys.argv[1]; q=lambda v:np.round(np.percentile(v,[1,10,50,90,99]),2).tolist(); pd.set_option('display.width',170)
def geo(d,x,y,l):
    L=sorted(d[l].unique(),key=lambda s:int(''.join(c for c in str(s) if c.isdigit()))); print(' layers',L,'cells per layer',[int((d[l]==k).sum()) for k in L])
    for k in (L[0],L[len(L)//2]):
        p=d.loc[d[l]==k,[x,y]].values.astype(float); print('  layer',k,'extent',q(p[:,0]),q(p[:,1]),'nearest neighbour',q(cKDTree(p).query(p,2)[0][:,1]),'duplicates',len(p)-len(np.unique(p,axis=0)))
    for a,b in zip(L[:-1],L[1:]):
        if L.index(a)%5==0: P=d.loc[d[l]==a,[x,y]].values.astype(float); Q=d.loc[d[l]==b,[x,y]].values.astype(float); print('  ',a,'->',b,'nearest cell in next section',q(cKDTree(Q).query(P)[0]))
for n,x,y in (('xenium_polyp_aligned_3_32_celltype','x_align','y_align'),('codex_sigmoid',None,None)):
    d=pd.read_csv(f'{D}/Datasets/{n}.csv.gz',low_memory=False); print('=====',n,d.shape,list(d.columns)); t=d.columns[-1]; print(d[t].value_counts(dropna=False).to_string())
    if x is None: x,y=[c for c in d.columns if 'align' in c.lower() and c.lower().startswith(('x','y'))][:2] if any('align' in c.lower() for c in d.columns) else ('x','y')
    l='layer' if 'layer' in d else 'array'; print(' columns used',x,y,l); geo(d,x,y,l)
    for c in ('nCount_RNA','predicted.CellType.score'):
        if c in d: print(' ',c,q(d[c].dropna()))
for s in ('','_replicate'):
    e=pd.read_csv(f'{D}/Skin_Deep_STARmap{s}_expression_matrix.csv'); p=pd.read_csv(f'{D}/Skin_Deep_STARmap{s}_spatial.csv'); print('===== skin',s,e.shape,p.shape,list(p.columns)); g=[c for c in e.columns if c in ('KRT5','KRT14','KRT1','KRT10','KRT15','SFN','CD3D','CD3E','CD3G','CD2','CD4','CD8A','MS4A1','CD79A','COL1A1','COL1A2','LUM','PECAM1','VWF','C1QA','CD14','PTPRC','ACTA2')]
    for c in p: print('  ',c,q(p[c]),'unique',p[c].nunique())
    print('   nn raw',q(cKDTree(p.values).query(p.values,2)[0][:,1])); print('   total per cell',q(e.select_dtypes('number').sum(1)))
    for c in g: print('   ',c,'mean %.2f'%e[c].mean(),'p50/90/99',q(e[c])[2:],'nonzero %.3f'%(e[c]>0).mean())
print('LOOK_DONE')
