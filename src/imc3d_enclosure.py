"""Are lymphocytes that look enclosed by epithelium on a section also enclosed in 3D?  Implements prereg/prereg_section3d.txt with addenda 1-2."""
import sys,os,glob,numpy as np,pandas as pd; from multiprocessing import Pool; from scipy import ndimage as nd; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from section3d import graph
DZ=2.; B=20.
CFG={'MainHer2':dict(ck=('panCK',4.85),ec=('E/P-Cadherin',1.88),pan=('CD45',.20),ly=[('CD3',.12),('CD20',.30),('CD8a',1.66)],st=[('Vimentin',.10),('SMA',1.10),('Collagen I',.34),('CD68',.20)],thin=0),
 'SecondHer2':dict(ck=('panCK',8.15),ec=('E/P-Cadherin',1.95),pan=('CD45',.85),ly=[('CD3',.43)],st=[('Vimentin',.11),('SMA',2.78),('Collagen I',.53),('CD68',.25)],thin=0),
 'LVIBlood':dict(ck=('panCK',4.25),ec=('E/P-Cadherin',4.59),pan=None,ly=[('CD3',1.93)],st=[('Vimentin',9.22),('SMA',12.14),('vWF',3.47),('CD34',.96)],thin=1),
 'LVILymph':dict(ck=('panCK',.32),ec=('E/P Cadherin',2.07),pan=('CD45RO_RA',3.82),ly=[('CD3',.72),('CD8a',1.98)],st=[('Vimentin',None),('SMA',None),('CD68',None),('CD31',None)],thin=1)}
def types(c,g,ke=1.,kl=1.):
    col=lambda n:c[n].values; ep=col(g['ck'][0])>g['ck'][1]*ke; l=np.any([col(n)>t*kl for n,t in g['ly']],0)
    if g['pan']: l&=col(g['pan'][0])>g['pan'][1]*kl
    s=np.any([col(n)>(t if t is not None else np.median(col(n))) for n,t in g['st']],0); amb=~ep&((col(g['ck'][0])>.5*g['ck'][1])|(col(g['ec'][0])>g['ec'][1])|~(l|s)); return ep,l&~ep,amb
def comp(n,e,w):
    k=~w[e[:,0]]&~w[e[:,1]]; l=connected_components(coo_matrix((np.ones(k.sum()),(e[k,0],e[k,1])),shape=(n,n)),directed=False)[1]; return l,np.bincount(l,minlength=n)
def reach(l,mark,n): return (np.bincount(l,mark,n)>0)[l]
def run(x,box,w,ly,S,e3,thin,small=20,w3=None,lab2=None):
    """x (z,y,x) um; S list of sections (ids, 2D xy, 2D edges). returns counts for lymphocytes and for all non-wall cells"""
    w3=w if w3 is None else w3; n=len(x); l,sz=comp(n,e3,w3); lat=((x[:,1:]<B)|(x[:,1:]>box[1:]-B)).any(1); zb=(x[:,0]<(DZ if thin else B))|(x[:,0]>box[0]-(DZ if thin else B)); nw=~w3
    RL=reach(l,lat&nw,n); RZ=reach(l,zb&nw,n); big=sz[l]>=small; op=(RL if thin else (RL|RZ))&big; se=~RL&~RZ; out=[]
    for ids,y,e in S:
        k=~w[ids[e[:,0]]]&~w[ids[e[:,1]]]; m=len(ids); q=connected_components(coo_matrix((np.ones(k.sum()),(e[k,0],e[k,1])),shape=(m,m)),directed=False)[1]; b=((y<B)|(y>box[1:]-B)).any(1)&~w[ids]; en=~w[ids]&~reach(q,b,m); i=ids[en]; c=w3[i]
        o=[]
        for f in (ly[i],np.ones(len(i),bool)): o+=[f.sum(),(f&~c&op[i]).sum(),(f&~c&se[i]).sum(),(f&c).sum()]
        out.append(o+[(~w[ids]).sum(),ly[ids].sum(),m]); 
        if lab2 is not None: lab2.append(i)
    return np.array(out)
def show(t,o):
    a=o.sum(0); f=lambda j:f'{a[j]} look enclosed, open {a[j+1]/max(a[j],1):.3f}, sealed {a[j+2]/max(a[j],1):.3f}, undetermined {1-(a[j+1]+a[j+2]+a[j+3])/max(a[j],1):.3f}'+(f', set to epithelium {a[j+3]/a[j]:.3f}' if a[j+3] else ''); return f'  {t:34s} LYMPHOCYTES {f(0)} || ALL NON-EPITHELIAL {f(4)}'
def sections(m,lab,zs,rmax=40.,touch=None):
    S=[]
    for z in zs:
        s=m[z]; u=np.unique(s); u=u[u>0]; y=np.array(nd.center_of_mass(s>0,s,u)); ids=np.searchsorted(lab,u)
        if touch is None: e=graph(y,rmax)
        else:
            t=touch[z]; p=np.concatenate([np.c_[t[1:].ravel(),t[:-1].ravel()],np.c_[t[:,1:].ravel(),t[:,:-1].ravel()]]); p=p[(p[:,0]!=p[:,1])&(p>0).all(1)]; p.sort(1); p=np.unique(p,axis=0); p=p[np.isin(p,u).all(1)]; e=np.searchsorted(u,p)
        S.append((ids,y,e))
    return S
def model(a):
    d,name=a; g=CFG[name]; rng=np.random.default_rng(1); f=glob.glob(f'{d}/{name}*Model/*/')[0]; import tifffile
    m=np.squeeze(tifffile.imread(glob.glob(f+'measured_mask*.tif')[0])).astype(np.int64); c=pd.read_csv(glob.glob(f+'*mean_intens*.csv')[0]).sort_values('label'); lab=c.label.values; u=np.unique(m); assert np.array_equal(u[u>0],lab)
    x=np.array(nd.center_of_mass(m>0,m,lab))*[DZ,1,1]; box=np.array(m.shape)*[DZ,1,1]; ep,ly,amb=types(c,g); o=[f'==== {name} {m.shape} cells {len(lab)} epithelial {ep.mean():.3f} lymphocytes {ly.sum()} ambiguous among non-epithelial {amb.sum()/(~ep).sum():.3f}'+(' THIN' if g['thin'] else '')]
    st=int(20/DZ); nz=m.shape[0]; z0=[nz//2] if g['thin'] else list(range(st,nz-st,st)); z1=[nz//2-4,nz//2+4] if g['thin'] else [z+st//2 for z in z0 if z+st//2<nz-st]; S=sections(m,lab,z0); e3=graph(x); R=lambda t,w,l,s=S,e=e3,**k:o.append(show(t,run(x,box,w,l,s,e,g['thin'],**k)))
    hit=[]; r0=run(x,box,ep,ly,S,e3,g['thin'],lab2=hit); o.append(show('PRIMARY',r0)); o.append(f'     per section enclosed lymphocytes {r0[:,0].tolist()} open {r0[:,1].tolist()} sealed {r0[:,2].tolist()}; share of non-epithelial cells that look enclosed {r0[:,4].sum()/r0[:,8].sum():.3f}, of lymphocytes {r0[:,0].sum()/max(r0[:,9].sum(),1):.3f}')
    R('STRICT OPEN',ep,ly,w3=ep|amb); R('minimum cluster 50',ep,ly,small=50); R('minimum cluster 200',ep,ly,small=200)
    R('edge limit 25 um',ep,ly,s=sections(m,lab,z0,25.),e=graph(x,25.)); R('sections shifted',ep,ly,s=sections(m,lab,z1))
    for ke,kl in ((.8,1),(1.2,1),(1,.8),(1,1.2)): E,Y,_=types(c,g,ke,kl); R(f'gates epithelial x{ke} lymph x{kl}',E,Y)
    for er in (.02,.05,.1): w=ep^(rng.random(len(ep))<er); R(f'label flips {er:.0%}',w,ly&~w)
    dist,ix=nd.distance_transform_edt(m==0,sampling=(DZ,1,1),return_indices=True); T=np.where(dist<=5,m[tuple(ix)],0); del ix,dist
    P=np.concatenate([np.unique(np.sort(np.stack([p.ravel(),q.ravel()],1)[(p!=q).ravel()&(p>0).ravel()&(q>0).ravel()],1),axis=0) for p,q in ((T[1:],T[:-1]),(T[:,1:],T[:,:-1]),(T[:,:,1:],T[:,:,:-1]))]); P=np.unique(P,axis=0); R('touching masks (within 10 um)',ep,ly,s=sections(m,lab,z0,touch=T),e=np.searchsorted(lab,P))
    sh=[run(x,box,(q:=rng.permutation(ep)),~q&(rng.random(len(ep))<ly.sum()/(~ep).sum()),S,e3,g['thin']) for _ in range(5)]; o.append(show('reference: types mixed at random',np.sum(sh,0)))
    if not g['thin']:        # how thick must a section be before the ring opens? cluster restricted to |z-z0|<=h reaches the lateral border with >=20 cells
        H=[4,6,10,15,20,30,50,80]; A=np.zeros((len(H),2))
        for z,i in zip(z0,hit):
            for j,h in enumerate(H):
                k=np.flatnonzero(abs(x[:,0]-z*DZ)<=h); k=np.union1d(k,i); mp=-np.ones(len(x),int); mp[k]=np.arange(len(k)); e=mp[e3]; e=e[(e>=0).all(1)]; l,sz=comp(len(k),e,ep[k]); y=x[k]; lat=((y[:,1:]<B)|(y[:,1:]>box[1:]-B)).any(1)&~ep[k]; q=reach(l,lat,len(k))&(sz[l]>=20); A[j]+=[(q[mp[i]]&ly[i]).sum(),q[mp[i]].sum()]
        t=r0.sum(0); o.append('     opens within +/- h um: '+' '.join(f'{h}:{p/max(t[0],1):.2f}/{q/max(t[4],1):.2f}' for h,(p,q) in zip(H,A))+'  (lymphocytes/all non-epithelial)')
    return '\n'.join(o)
if __name__=='__main__':
    with Pool(4) as p:
        for s in p.imap(model,[(sys.argv[1],n) for n in CFG]): print(s,flush=True)
    print('ENCLOSURE3D_DONE')
