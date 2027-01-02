"""3D IMC: cell geometry and marker distributions, used to fix the gates. Computes NO enclosure, adjacency or neighbourhood."""
import sys,os,glob,numpy as np,pandas as pd; from multiprocessing import Pool; from scipy import ndimage as nd; from sklearn.mixture import GaussianMixture
def rd(p):
    import tifffile; return np.squeeze(tifffile.imread(p))
EP=['panCK','E/P Cadherin','E/P-Cadherin','E_P-Cadherin','CK8/18','CK8-18','CK7','CK19','CK5','CK14','Her2','HER2','GATA3']; LY=['CD3','CD20','CD8a','CD8','CD4','CD45','CD45RO_RA','CD138']; ST=['Vimentin','SMA','CollagenI','Collagen I','CD31','vWF','CD68','CD163','CD34']
def gmm(v):
    x=np.log1p(np.clip(v,0,None)); x=x+np.random.default_rng(0).normal(0,1e-3,len(x)); g=GaussianMixture(2,random_state=0,n_init=3).fit(x[:,None]); a,b=np.argsort(g.means_.ravel()); t=np.linspace(g.means_[a,0],g.means_[b,0],400); q=g.predict_proba(t[:,None])[:,b]
    k=np.flatnonzero(q>.5); th=t[k[0]] if len(k) else np.nan; d=(g.means_[b,0]-g.means_[a,0])/np.sqrt(g.covariances_.ravel().mean()); return float(np.expm1(th)),d,(x>th).mean()
def one(d):
    o=[f'==== {os.path.basename(d)}']; f=glob.glob(f'{d}/*/'); f=f[0]
    for p in sorted(glob.glob(f+'*.csv')): o.append(f'  {os.path.basename(p)} {os.path.getsize(p)}')
    mp=sorted(p for p in glob.glob(f+'**/*.tif*',recursive=True) if 'mask' in os.path.basename(p).lower()); M={}
    for p in mp:
        m=rd(p); o.append(f'  mask {os.path.basename(p)} shape {m.shape} {m.dtype} labels {len(np.unique(m))-1} filled {(m>0).mean():.3f}'); M[os.path.basename(p)[:4]]=m
    ip=[p for p in glob.glob(f+'*mean_intens*.csv')]; c=pd.read_csv(ip[0]) if ip else None
    if c is None: return '\n'.join(o+['  NO INTENSITY TABLE'])
    o.append(f'  table {c.shape} columns: '+' '.join(c.columns))
    for k,m in M.items():
        ids=np.unique(m); ids=ids[ids>0]; o.append(f'  {k}: table labels in mask {np.isin(c.label,ids).mean():.3f}, mask labels in table {np.isin(ids,c.label).mean():.3f}')
        s=nd.find_objects(m); s=[x for x in s if x]; e=np.array([[y.stop-y.start for y in x] for x in s]); o.append(f'     median extent (z,y,x) {np.median(e,0)}, voxels per cell median {np.median(np.bincount(m.ravel())[ids]):.0f}')
    for g in (EP,LY,ST):
        for n in g:
            if n in c: t,sep,fr=gmm(c[n].values); q=np.percentile(c[n],[10,50,90,99]); o.append(f'  {n:13s} p10/50/90/99 {q[0]:.2f} {q[1]:.2f} {q[2]:.2f} {q[3]:.2f} | 2-group cut {t:.2f} separation {sep:.1f} above {fr:.3f}')
    k=[n for n in EP[:10]+LY+ST if n in c]; R=np.log1p(c[k].clip(lower=0)).corr(method='spearman').round(2)
    for n in [x for x in k if x in('panCK','CD3','CD20')]: o.append(f'  rank correlation {n}: '+' '.join(f'{j}={R.loc[n,j]}' for j in k if j!=n))
    return '\n'.join(o)
if __name__=='__main__':
    D=sorted(x for x in glob.glob(sys.argv[1]+'/*Model') if os.path.isdir(x))
    with Pool(len(D)) as p:
        for s in p.imap(one,D): print(s,flush=True)
    print('GATE_DONE')
