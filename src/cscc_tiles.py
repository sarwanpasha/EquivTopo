# cSCC (Histo-Miner, Zenodo 13986860): sample K tissue tiles per slide, same rule as stad_tiles.py, at 0.5 um/px (1024 px = 512 um) for HoVer-NeXt.
import zlib, os, sys, glob, numpy as np, cv2, openslide
from multiprocessing import Pool
W='/path/to/EquivTopo_work'; SRC='/path/to/scratch/equivTopo_ext/cscc/cSCC_CPI'
OUT=f'{W}/datasets/cscc/png05'; os.makedirs(OUT, exist_ok=True)
K=int(os.environ.get('K', 12)); T=1024; MPP=0.5
def one(f):
    try:
        s=openslide.OpenSlide(f); mpp0=float(s.properties.get('openslide.mpp-x', 0.25))
        base=os.path.basename(f); case=base.rsplit('.',1)[0]; tag='R' if os.path.basename(os.path.dirname(f))=='response' else 'N'
        th=np.array(s.get_thumbnail((s.dimensions[0]//64, s.dimensions[1]//64)).convert('RGB'))
        sx=s.dimensions[0]/th.shape[1]; sy=s.dimensions[1]/th.shape[0]
        hsv=cv2.cvtColor(th, cv2.COLOR_RGB2HSV); m=((hsv[...,1]>20)&(hsv[...,2]<235)&(hsv[...,2]>40)).astype(np.uint8)
        m=cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
        side=T*MPP/mpp0; r=int(np.ceil(side/2/sx))+1
        frac=cv2.blur(m.astype(np.float32), (2*r+1,2*r+1)) # tissue fraction of the tile window
        ys,xs=np.nonzero((frac>=0.6)&(m>0))
        if len(xs)==0: return base, 0
        rng=np.random.default_rng(zlib.crc32(base.encode())); picked=[]
        g=cv2.cvtColor(th, cv2.COLOR_RGB2GRAY).astype(np.float32); dens=cv2.blur(255-g, (2*r+1,2*r+1)) # cellularity proxy: favour nuclei-dense (tumour/immune) regions
        sc=dens[ys,xs]+rng.normal(0, 5, len(xs))
        for i in np.argsort(-sc):
            cx,cy=xs[i]*sx, ys[i]*sy
            if all((cx-a)**2+(cy-b)**2 > (1.0*side)**2 for a,b in picked): picked.append((cx,cy))
            if len(picked)==K: break
        for k,(cx,cy) in enumerate(picked):
            p=f'{OUT}/{case}__{tag}__{k:02d}.png'
            if os.path.exists(p): continue
            im=np.array(s.read_region((int(cx-side/2), int(cy-side/2)), 0, (int(side), int(side))).convert('RGB'))
            im=cv2.resize(im, (T,T), interpolation=cv2.INTER_AREA)
            cv2.imwrite(p, im[...,::-1])
        return base, len(picked)
    except Exception as e:
        return os.path.basename(f), f'ERR {e}'
if __name__=='__main__':
    fs=sorted(glob.glob(f'{SRC}/*/*.ndpi'))
    with Pool(int(os.environ.get('P', 64))) as p:
        for k,(b,n) in enumerate(p.imap_unordered(one, fs)):
            if k%50==0 or not isinstance(n,int): print(k, b, n, flush=True)
    L=sorted(glob.glob(f'{OUT}/*.png')); open(f'{W}/datasets/cscc/png05_list.txt','w').write('\n'.join(L)+'\n'); print('tiles', len(L))
