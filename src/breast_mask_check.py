"""Geometry of the published epithelial masks. Deliberately computes NO enclosure and uses NO outcome."""
import sys,os,glob,re,numpy as np,pandas as pd; from multiprocessing import Pool; from scipy import ndimage as nd
try: import tifffile; rd=tifffile.imread
except ImportError:
    from PIL import Image; Image.MAX_IMAGE_PIXELS=None; rd=lambda p:np.array(Image.open(p))
D=sys.argv[1]; U=['ImageNumber','ObjectNumber','metabric_id','is_epithelial','Location_Center_X','Location_Center_Y']
def one(a):
    p,n,x=a
    try:
        m=np.squeeze(rd(p)); raw=(m.dtype.str,len(np.unique(m))); m=m>0; H,W=m.shape[-2:]; X,Y,e=x.T; i,j=np.clip(Y.astype(int),0,H-1),np.clip(X.astype(int),0,W-1); s=m[i,j]; e=e>0
        hl,nh=nd.label(~m); hs=np.bincount(hl.ravel())[1:]; l,nc=nd.label(m); q=hl[i,j]; small=(hs<300)
        ins=small[q-1]&(q>0)
        g=nd.gaussian_filter(m.astype(float),10)>.5
        return dict(H=H,W=W,mx=X.max(),my=Y.max(),frac=m.mean(),vals=raw[1],comps=nc,holes_small=int(small.sum()),epi_in=s[e].mean() if e.any() else np.nan,non_in=s[~e].mean() if (~e).any() else np.nan,agree=(s==e).mean(),non_in_smallhole=(ins&~e).sum(),non_in_smoothed=(g[i,j]&~e).sum(),non=(~e).sum(),n=len(e))
    except Exception as x_: return dict(err=f'{os.path.basename(p)} {x_}'[:120])
if __name__=='__main__':
    d=pd.read_csv(f'{D}/SingleCells.csv',usecols=U); g={(k[0].replace('-',''),int(k[1])):v[['Location_Center_X','Location_Center_Y','is_epithelial']].values.astype(float) for k,v in d.groupby(['metabric_id','ImageNumber'])}
    J=[]; miss=0
    for p in sorted(glob.glob(f'{D}/Images/*_Epith*Mask.tiff')):
        k=re.match(r'(MB-?\d+)_(\d+)_',os.path.basename(p)); k=(k[1].replace('-',''),int(k[2])) if k else None
        if k in g: J.append((p,k,g[k]))
        else: miss+=1
    with Pool(int(os.environ.get('P',2))) as p: R=p.map(one,J,chunksize=2)
    bad=[r['err'] for r in R if 'err' in r]; R=pd.DataFrame([r for r in R if 'err' not in r]); print('images',len(R),'unmatched',miss,'failed',len(bad),bad[:2],'| cell tables without image',len(g)-len(J)); print(R.describe(percentiles=[.1,.5,.9]).T.round(3).to_string()); print('pooled: non-epithelial cells',int(R.non.sum()),'in small mask holes',int(R.non_in_smallhole.sum()),'inside smoothed outline',int(R.non_in_smoothed.sum())); print('MASKCHECK_DONE')
