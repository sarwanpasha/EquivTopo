"""Colon polyp, 30 serial sections: are T cells that look enclosed by epithelium on a section enclosed in the stack? prereg/prereg_polyp.txt"""
import sys,os,numpy as np,pandas as pd; from scipy import ndimage as nd; from multiprocessing import Pool
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from stack3d import stack_edges,comp
EP=['Goblet','Immature Goblet','TA1','TA2','CyclingTA','Stem','Enterocytes','Immature Enterocytes','Enterocyte Progenitors','Best4+ Enterocytes','Tuft','Enteroendocrine']
T=['CD8+','CD4+','Naive T','Tregs','ILCs']; BL=['Naive B','Memory B','GC','Plasma']
def inner(xy,lay,m=30.):
    o=np.zeros(len(xy),bool); lo=xy.min(0)-100; n=((xy.max(0)+100-lo)/10).astype(int)+1
    for k in np.unique(lay): i=np.flatnonzero(lay==k); b=((xy[i]-lo)/10).astype(int); g=np.zeros(n,bool); g[b[:,0],b[:,1]]=1; g=nd.binary_closing(g,iterations=5); o[i]=nd.distance_transform_edt(g)[b[:,0],b[:,1]]*10>m
    return o
def run(xy,lay,w,start,ok,link=10.,rmax=40.,small=10,big=200,strict=None,I=None,keep=False):
    """share of section-enclosed start cells that open. w: wall on the section; strict: cells additionally treated as wall BETWEEN and WITHIN all sections except
    the start cell's own cluster (implemented by re-clustering; a start cell that is itself ambiguous is excluded by 'start')."""
    n=len(w)
    if I is None: I=stack_edges(xy,lay,rmax,link)
    l2,s2=comp(I[0],w,n); enc=~w&(s2[l2]<=small)&ok; q=np.flatnonzero(enc&start); w3=w if strict is None else (w|strict)&~start
    e=np.r_[I[0],I[1]]; l3,s3=comp(e,w3,n); sz=s3[l3]; op=sz[q]>=big; end=np.bincount(l3,((lay==lay.min())|(lay==lay.max()))&~w3,n)[l3][q]>0
    # one-step opening: a linked cell in a neighbouring section that belongs to a large non-epithelial cluster of its own section; same for interior epithelial cells
    bigsec=~w3&(s2[l2]>small); d=np.zeros(n,bool); a,b=I[1].T; d[a[bigsec[b]]]=1; d[b[bigsec[a]]]=1; nb=np.zeros(n,bool); a,b=I[0].T; nb[a[~w[b]]]=1; nb[b[~w[a]]]=1; pe=w&~nb&ok; single=q[s2[l2[q]]==1]
    r=dict(n=len(q),open=op.mean() if len(q) else np.nan,sealed=(~op&~end).mean() if len(q) else np.nan,one_T=d[single].mean() if len(single) else np.nan,n_single=len(single),one_ep=d[pe].mean(),looks=(enc&start).sum()/max((ok&start).sum(),1))
    return (r,q,op) if keep else r
def boot(xy,lay,q,op,B=2000,tile=200.):
    t=pd.factorize(pd.MultiIndex.from_arrays(((xy[q]//tile).astype(int)).T))[0]; k=t.max()+1; a=np.bincount(t,op,k); b=np.bincount(t,minlength=k); r=np.random.default_rng(0); i=r.integers(0,k,(B,k)); v=a[i].sum(1)/b[i].sum(1); return v,k
def fmt(r): return f"enclosed {r['n']:6d} ({r['looks']:.3f} of eligible) | OPEN {r['open']:.3f} sealed {r['sealed']:.3f} | single cells: one-step open {r['one_T']:.3f} (n={r['n_single']}) vs interior epithelium {r['one_ep']:.3f}"
def block(a):
    d,(lo,hi),tag=a; d=d[(d.layer>=lo)&(d.layer<=hi)].reset_index(drop=True); xy=d[['x_align','y_align']].values.astype(float); lay=d.layer.values.astype(int); t=d.cell_type.values.astype(str); sc=d['predicted.CellType.score'].values; nc=d.nCount_RNA.values
    w=np.isin(t,EP); c=(sc>=.5)&(nc>=10); m=4 if hi-lo>12 else 2; ok=inner(xy,lay)&(lay>=lo+m)&(lay<=hi-m); tc=np.isin(t,T)&c; amb=~w&~c; o=[f'==== sections {lo}-{hi} {tag}: cells {len(d)} epithelial {w.mean():.3f} T cells {np.isin(t,T).sum()} confident {tc.sum()} ambiguous among non-epithelial {amb.sum()/(~w).sum():.3f}']
    I=stack_edges(xy,lay,40.,10.); R=lambda s,*b,**k:o.append(f'  {s:38s} '+fmt(run(xy,lay,*b,**k)))
    r,q,op=run(xy,lay,w,tc,ok,I=I,keep=True); v,k=boot(xy,lay,q,op); o.append(f'  {"ORDINARY":38s} '+fmt(r)+f' | 95% CI {np.percentile(v,2.5):.3f}-{np.percentile(v,97.5):.3f} ({k} tiles)')
    s,q,op=run(xy,lay,w,tc,ok,I=I,strict=amb,keep=True); v,_=boot(xy,lay,q,op); o.append(f'  {"PRIMARY STRICT":38s} '+fmt(s)+f' | 95% CI {np.percentile(v,2.5):.3f}-{np.percentile(v,97.5):.3f}')
    xs=xy.copy(); xs[lay%2==1]+=[60.,0]; Is=(I[0],stack_edges(xs,lay,40.,10.)[1]); z,q2,op2=run(xy,lay,w,tc,ok,I=Is,strict=amb,keep=True); v2,_=boot(xy,lay,q2,op2); df=v-v2; o.append(f'  {"CONTROL every other section moved 60 um":38s} '+fmt(z)+f' | strict minus control 95% CI {np.percentile(df,2.5):+.3f} to {np.percentile(df,97.5):+.3f}')
    for L in (6.,8.,12.): R(f'strict, link {L:.0f} um',w,tc,ok,I=(I[0],stack_edges(xy,lay,40.,L)[1]),strict=amb)
    R('strict, edge limit 25 um',w,tc,ok,I=stack_edges(xy,lay,25.,10.),strict=amb)
    for b in (50,1000): R(f'strict, open = {b}+ profiles',w,tc,ok,I=I,strict=amb,big=b)
    R('strict, single cells only',w,tc,ok,I=I,strict=amb,small=1); c7=(sc>=.7)&(nc>=20); R('stricter labels (0.7, 20 counts)',w,np.isin(t,T)&c7,ok,I=I,strict=~w&~c7)
    R('strict, CD8+ only',w,tc&(t=='CD8+'),ok,I=I,strict=amb); R('strict, B and plasma cells',w,np.isin(t,BL)&c,ok,I=I,strict=amb); R('strict, all non-epithelial',w,~w&c,ok,I=I,strict=amb)
    return '\n'.join(o)
if __name__=='__main__':
    d=pd.read_csv(sys.argv[1]+'/Datasets/xenium_polyp_aligned_3_32_celltype.csv.gz')
    with Pool(2) as p:
        for s in p.imap(block,[(d,(3,22),'PRIMARY BLOCK'),(d,(23,32),'second block, same polyp')]): print(s,flush=True)
    print('POLYP_DONE')
