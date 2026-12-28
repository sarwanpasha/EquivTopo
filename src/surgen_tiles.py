# SurGen SR386 (CZI, 0.1112 um/px): sample K tissue tiles per slide at 0.5 um/px (1024 px = 512 um), same rule as stad_tiles.py.
import zlib, os, sys, glob, re, numpy as np, cv2
from multiprocessing import Pool
from pylibCZIrw import czi as pyczi
W='/path/to/EquivTopo_work'; SRC='/path/to/scratch/equivTopo_ext/surgen/wsi'
OUT=f'{W}/datasets/surgen/png05'; os.makedirs(OUT, exist_ok=True)
K=int(os.environ.get('K', 12)); T=1024; MPP=0.5; MPP0=0.1112; THMPP=16.0  # thumbnail ~16 um/px, as a 0.25 um/px slide at 1/64
def one(f):
    try:
        base=os.path.basename(f); mm=re.search(r'_T(\d+)_(\d+)', base); case=f'T{int(mm.group(1))}'; tag=mm.group(2)
        with pyczi.open_czi(f) as c:
            R=c.total_bounding_rectangle; x0,y0,w,h=R[0],R[1],R[2],R[3]
            th=np.ascontiguousarray(c.read(roi=(x0,y0,w,h), zoom=MPP0/THMPP)[...,:3][...,::-1])  # BGR -> RGB
            sx=w/th.shape[1]; sy=h/th.shape[0]
            hsv=cv2.cvtColor(th, cv2.COLOR_RGB2HSV); m=((hsv[...,1]>20)&(hsv[...,2]<235)&(hsv[...,2]>40)).astype(np.uint8)
            m=cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
            side=T*MPP/MPP0; r=int(np.ceil(side/2/sx))+1
            frac=cv2.blur(m.astype(np.float32), (2*r+1,2*r+1))
            ys,xs=np.nonzero((frac>=0.6)&(m>0))
            if len(xs)==0: return base, 0
            rng=np.random.default_rng(zlib.crc32(base.encode())); picked=[]
            g=cv2.cvtColor(th, cv2.COLOR_RGB2GRAY).astype(np.float32); g[m==0]=255; dens=cv2.blur(255-g, (2*r+1,2*r+1))
            sc=dens[ys,xs]+rng.normal(0, 5, len(xs))
            for i in np.argsort(-sc):
                cx,cy=xs[i]*sx, ys[i]*sy
                if all((cx-a)**2+(cy-b)**2 > (1.0*side)**2 for a,b in picked): picked.append((cx,cy))
                if len(picked)==K: break
            for k,(cx,cy) in enumerate(picked):
                p=f'{OUT}/{case}__{tag}__{k:02d}.png'
                if os.path.exists(p): continue
                im=c.read(roi=(int(x0+cx-side/2), int(y0+cy-side/2), int(side), int(side)), zoom=MPP0/MPP)[...,:3]
                im=cv2.resize(np.ascontiguousarray(im), (T,T), interpolation=cv2.INTER_AREA)
                cv2.imwrite(p, im)  # pylibCZIrw returns BGR
        return base, len(picked)
    except Exception as e:
        return os.path.basename(f), f'ERR {str(e)[:150]}'
if __name__=='__main__':
    fs=sorted(glob.glob(f'{SRC}/*.czi'))
    if len(sys.argv)>1: fs=fs[:int(sys.argv[1])]
    with Pool(int(os.environ.get('PT', 24))) as p:
        for k,(b,n) in enumerate(p.imap_unordered(one, fs)):
            if k%25==0 or not isinstance(n,int) or n<K: print(k, b, n, flush=True)
    L=sorted(glob.glob(f'{OUT}/*.png')); open(f'{W}/datasets/surgen/png05_list.txt','w').write('\n'.join(L)+'\n'); print('tiles', len(L), 'slides', len({os.path.basename(x).split('__')[0] for x in L}))
