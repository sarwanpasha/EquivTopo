# SurGen SR386 without downloading whole slides: the CZI subblock directory is read over HTTP range requests and only the byte
# ranges needed for the thumbnail and the K tiles are written into a sparse local copy, which pylibCZIrw then reads exactly as
# it would read the full file.  Tile selection is the code of surgen_tiles.py / stad_tiles.py.
import os, sys, re, struct, time, zlib, glob, urllib.request, numpy as np, cv2
from multiprocessing import Pool
from pylibCZIrw import czi as pyczi
W='/path/to/EquivTopo_work'; E='/path/to/scratch/equivTopo_ext/surgen'
U='https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR386_WSIs'
OUT=os.environ.get('TEST_OUT', f'{W}/datasets/surgen/png05'); SP=f'{E}/sparse'; ST=os.environ.get('TEST_OUT', f'{E}/status')
for d in (OUT, SP, ST): os.makedirs(d, exist_ok=True)
K=int(os.environ.get('K', 12)); T=1024; MPP=0.5; MPP0=0.1112; THMPP=16.0

def http(url, a=None, b=None, head=False, tries=60):
    err=None
    for i in range(tries):
        try:
            rq=urllib.request.Request(url, method='HEAD' if head else 'GET')
            if a is not None: rq.add_header('Range', f'bytes={a}-{b-1}')
            with urllib.request.urlopen(rq, timeout=180) as r:
                if head: return int(r.headers['Content-Length'])
                d=r.read()
                if r.status!=206 or len(d)!=b-a: raise IOError(f'bad range reply {r.status} {len(d)} != {b-a}')
                return d
        except Exception as e:
            err=e; time.sleep(min(120, 5*(i+1)))
    raise IOError(f'http failed {os.path.basename(url)} {a} {b}: {str(err)[:80]}')

class Sparse:
    def __init__(s, base):
        s.url=f'{U}/{base}'; s.path=f'{SP}/{base}'; s.size=http(s.url, head=True); s.have=[]; s.bytes=0
        with open(s.path, 'wb') as f: f.truncate(s.size)
    def fetch(s, ivs):
        merged=[]
        for a,b in sorted((max(0,int(a)), min(s.size,int(b))) for a,b in ivs):
            if b<=a: continue
            if merged and a-merged[-1][1]<=262144: merged[-1][1]=max(merged[-1][1], b)
            else: merged.append([a,b])
        with open(s.path, 'r+b') as f:
            for a,b in merged:
                if any(x<=a and b<=y for x,y in s.have): continue
                for c in range(a, b, 16<<20):
                    d=http(s.url, c, min(b, c+(16<<20))); f.seek(c); f.write(d); s.bytes+=len(d)
                s.have.append((a,b))
    def get(s, a, b):
        s.fetch([(a,b)])
        with open(s.path, 'rb') as f:
            f.seek(a); return f.read(b-a)
    def seg(s, pos, name):  # fetch a whole segment (32-byte header + allocated size)
        h=s.get(pos, pos+32); assert h[:len(name)]==name, (name, h[:16]); n=struct.unpack_from('<q', h, 16)[0]
        return s.get(pos, pos+32+n)

def parse(s):
    h=s.get(0, 544); assert h[:10]==b'ZISRAWFILE', h[:16]
    dirpos, metapos=struct.unpack_from('<qq', h, 84); attpos=struct.unpack_from('<q', h, 104)[0]
    D=s.seg(dirpos, b'ZISRAWDIRECTORY'); s.seg(metapos, b'ZISRAWMETADATA')
    if attpos>0: s.seg(attpos, b'ZISRAWATTDIR')
    n=struct.unpack_from('<i', D, 32)[0]; o=32+128; ents=[]
    for _ in range(n):
        sch, pt, pos, part, comp, pyr, r1, r2, nd=struct.unpack_from('<2siqiiBB4si', D, o); o+=32; assert sch==b'DV', sch
        dm={}
        for _ in range(nd):
            nm, st, sz, sc, ss=struct.unpack_from('<4siifi', D, o); o+=20; dm[nm.rstrip(b'\0').decode()]=(st, sz, ss)
        X=dm['X']; Y=dm['Y']; ents.append([max(1, int(round(X[1]/max(1, X[2])))), X[0], X[1], Y[0], Y[1], pos, 0])
    ps=sorted({e[5] for e in ents}|{dirpos, metapos, s.size}|({attpos} if attpos>0 else set()))
    nxt={p: q for p, q in zip(ps[:-1], ps[1:])}
    for e in ents: e[6]=min(nxt[e[5]], e[5]+(96<<20))
    return ents

def one(base):
    st=f'{ST}/{base}.txt'
    if os.path.exists(st): return base, open(st).read().strip()
    try:
        mm=re.search(r'_T(\d+)_(\d+)', base); case=f'T{int(mm.group(1))}'; tag=mm.group(2)
        s=Sparse(base); ents=parse(s); F=sorted({e[0] for e in ents})
        def lev(z):
            c=[f for f in F if f<=1/z+1e-6]; return max(c) if c else min(F)
        lt=lev(MPP0/THMPP); fin=[f for f in F if f<lt]; L={lt}|({max(fin)} if fin else set())
        s.fetch([(e[5], e[6]) for e in ents if e[0] in L])
        with pyczi.open_czi(s.path) as c:
            R=c.total_bounding_rectangle; x0,y0,w,h=R[0],R[1],R[2],R[3]
            th=np.ascontiguousarray(c.read(roi=(x0,y0,w,h), zoom=MPP0/THMPP)[...,:3][...,::-1])
        sx=w/th.shape[1]; sy=h/th.shape[0]
        hsv=cv2.cvtColor(th, cv2.COLOR_RGB2HSV); m=((hsv[...,1]>20)&(hsv[...,2]<235)&(hsv[...,2]>40)).astype(np.uint8)
        m=cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3,3),np.uint8))
        side=T*MPP/MPP0; r=int(np.ceil(side/2/sx))+1
        frac=cv2.blur(m.astype(np.float32), (2*r+1,2*r+1))
        ys,xs=np.nonzero((frac>=0.6)&(m>0)); picked=[]
        if len(xs):
            rng=np.random.default_rng(zlib.crc32(base.encode()))
            g=cv2.cvtColor(th, cv2.COLOR_RGB2GRAY).astype(np.float32); g[m==0]=255; dens=cv2.blur(255-g, (2*r+1,2*r+1))
            sc=dens[ys,xs]+rng.normal(0, 5, len(xs))
            for i in np.argsort(-sc):
                cx,cy=xs[i]*sx, ys[i]*sy
                if all((cx-a)**2+(cy-b)**2 > (1.0*side)**2 for a,b in picked): picked.append((cx,cy))
                if len(picked)==K: break
            l0=lev(MPP0/MPP); mg=4*l0+64; need=[]
            for cx,cy in picked:
                X0=x0+cx-side/2; Y0=y0+cy-side/2
                need+=[(e[5], e[6]) for e in ents if e[0]==l0 and e[1]<X0+side+mg and e[1]+e[2]>X0-mg and e[3]<Y0+side+mg and e[3]+e[4]>Y0-mg]
            s.fetch(need)
            with pyczi.open_czi(s.path) as c:
                for k,(cx,cy) in enumerate(picked):
                    p=f'{OUT}/{case}__{tag}__{k:02d}.png'
                    if os.path.exists(p): continue
                    im=c.read(roi=(int(x0+cx-side/2), int(y0+cy-side/2), int(side), int(side)), zoom=MPP0/MPP)[...,:3]
                    cv2.imwrite(p, cv2.resize(np.ascontiguousarray(im), (T,T), interpolation=cv2.INTER_AREA))
        res=f'{len(picked)} levels={F} thumb={lt} tile={lev(MPP0/MPP)} MB={s.bytes/1e6:.1f} of {s.size/1e6:.0f}'
        open(st, 'w').write(res); os.remove(s.path)
        return base, res
    except Exception as e:
        return base, f'ERR {type(e).__name__} {str(e)[:160]}'

if __name__=='__main__':
    L=[x.strip() for x in open(f'{E}/list.txt') if x.strip()]
    if len(sys.argv)>1: L=sys.argv[1:]
    bad=0; tot=0.0
    with Pool(int(os.environ.get('PT', 6))) as p:
        for k,(b,res) in enumerate(p.imap_unordered(one, L)):
            bad+=res.startswith('ERR'); mb=re.search(r'MB=([\d.]+)', res); tot+=float(mb.group(1)) if mb else 0
            if k%20==0 or res.startswith('ERR') or res.startswith('0'): print(k, b, res, flush=True)
    P=sorted(glob.glob(f'{OUT}/*.png')); print('slides', len(L), 'errors', bad, 'tiles', len(P), 'slides with tiles', len({os.path.basename(x).split('__')[0] for x in P}), 'fetched GB %.1f' % (tot/1e3))
    if len(sys.argv)==1:
        open(f'{W}/datasets/surgen/png05_list.txt','w').write('\n'.join(P)+'\n')
        if bad==0: open(f'{E}/TILES_COMPLETE','w').write(time.ctime()+'\n')
