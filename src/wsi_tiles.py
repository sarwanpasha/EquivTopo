"""Tile whole slides of the four further cohorts (prereg_more.txt): K tissue tiles per slide by the STAD rule
(same selection code as stad_tiles.py / cscc_tiles.py), 1024 px at 0.5 um/px, for HoVer-NeXt.
usage: wsi_tiles.py <cptac|orionfull|impress|hancock>      env: W (work dir), EXT (download dir), K, P
Tile name: <patient>__<slidekey>__<kk>.png ; manifest.csv maps patient/slidekey to the source file."""
import zlib, os, sys, re, glob, csv, shutil, zipfile, numpy as np, cv2
from multiprocessing import Pool
DS = sys.argv[1]; W = os.environ['W']; E = os.environ['EXT']
OUT = f'{W}/datasets/{DS}/png05'; os.makedirs(OUT, exist_ok=True)
K = int(os.environ.get('K', 12)); T = 1024; MPP = 0.5


class OS:  # openslide: svs, ndpi, DICOM series (openslide >= 4)
    def __init__(self, f):
        import openslide
        self.s = openslide.OpenSlide(f); self.dim = self.s.dimensions
        self.mpp = float(self.s.properties.get('openslide.mpp-x', 0) or 0)
    def thumb(self):
        return np.array(self.s.get_thumbnail((self.dim[0] // 64, self.dim[1] // 64)).convert('RGB'))
    def read(self, x, y, side):
        return np.array(self.s.read_region((x, y), 0, (side, side)).convert('RGB'))


class TF:  # pyramidal OME-TIFF (RGB H&E): full-resolution level held in memory
    def __init__(self, f):
        import tifffile
        with tifffile.TiffFile(f) as t:
            s = t.series[0]; a = s.asarray(); ax = s.axes
            m = re.search(r'PhysicalSizeX="([0-9.eE+-]+)"', t.ome_metadata or '')
        if ax[0] in 'CS' and a.shape[0] <= 4: a = np.moveaxis(a, 0, -1)
        self.a = a[..., :3]; self.dim = (a.shape[1], a.shape[0]); self.mpp = float(m.group(1)) if m else 0
    def thumb(self):
        return cv2.resize(self.a[::8, ::8], (self.dim[0] // 64, self.dim[1] // 64), interpolation=cv2.INTER_AREA)
    def read(self, x, y, side):
        o = np.full((side, side, 3), 255, np.uint8); H, Wd = self.a.shape[:2]
        x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + side, Wd), min(y + side, H)
        if x1 > x0 and y1 > y0: o[y0 - y:y1 - y, x0 - x:x1 - x] = self.a[y0:y1, x0:x1]
        return o


def dcframe(b):
    """one encapsulated frame -> RGB. The CPTAC series are JPEG 2000 codestreams that decode straight to RGB
    (their header says YBR_FULL_422, which is why OpenSlide refuses them and why no colour conversion is applied here)."""
    if b[:2] == b'\xff\xd8':
        t = cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)
        if t is None: raise RuntimeError('JPEG frame decode failed')
        return t[..., ::-1]
    import imagecodecs
    t = imagecodecs.jpeg2k_decode(b)
    return np.ascontiguousarray(t[..., :3]) if t.ndim == 3 else np.repeat(t[..., None], 3, 2)


class DC:  # DICOM WSI series read frame by frame (for JPEG YBR_FULL_422 series that OpenSlide 4.0 rejects)
    def __init__(self, d):
        import pydicom
        self.L = []
        for f in glob.glob(d + '*.dcm'):
            h = pydicom.dcmread(f, stop_before_pixels=True)
            if 'VOLUME' in list(h.get('ImageType', [])) and h.get('TotalPixelMatrixColumns'): self.L.append((int(h.TotalPixelMatrixColumns), f, h))
        self.L.sort(key=lambda t: -t[0]); w, f, h = self.L[0]; self.dim = (w, int(h.TotalPixelMatrixRows)); self.c = {}
        try: self.mpp = float(h.SharedFunctionalGroupsSequence[0].PixelMeasuresSequence[0].PixelSpacing[0]) * 1000
        except Exception: self.mpp = 0
    def lev(self, k):
        if k not in self.c:
            import pydicom
            from pydicom.encaps import generate_frames
            ds = pydicom.dcmread(self.L[k][1]); n = int(ds.get('NumberOfFrames', 1)); fr = list(generate_frames(ds.PixelData, number_of_frames=n))
            tw, th = int(ds.Columns), int(ds.Rows); nc = -(-int(ds.TotalPixelMatrixColumns) // tw)
            if str(ds.get('DimensionOrganizationType', '')) == 'TILED_FULL' or 'PerFrameFunctionalGroupsSequence' not in ds:
                pos = {(i % nc, i // nc): i for i in range(n)}
            else:
                pos = {}
                for i, g in enumerate(ds.PerFrameFunctionalGroupsSequence):
                    q = g.PlanePositionSlideSequence[0]
                    pos[((int(q.ColumnPositionInTotalImagePixelMatrix) - 1) // tw, (int(q.RowPositionInTotalImagePixelMatrix) - 1) // th)] = i
            self.c = {k: (fr, pos, tw, th, int(ds.TotalPixelMatrixColumns), int(ds.TotalPixelMatrixRows))}   # one level in memory at a time
        return self.c[k]
    def region(self, k, x, y, w, h):
        fr, pos, tw, th, W_, H_ = self.lev(k); o = np.full((h, w, 3), 255, np.uint8)
        for ty in range(max(y, 0) // th, min(y + h, H_ - 1) // th + 1):
            for tx in range(max(x, 0) // tw, min(x + w, W_ - 1) // tw + 1):
                i = pos.get((tx, ty))
                if i is None: continue
                t = dcframe(fr[i]); X, Y = tx * tw - x, ty * th - y
                x0, y0, x1, y1 = max(X, 0), max(Y, 0), min(X + t.shape[1], w), min(Y + t.shape[0], h)
                if x1 > x0 and y1 > y0: o[y0:y1, x0:x1] = t[y0 - Y:y1 - Y, x0 - X:x1 - X]
        return o
    def thumb(self):
        k = max(i for i, t in enumerate(self.L) if t[0] >= min(self.dim[0] // 64, self.L[-1][0]) and (t[0] >= self.dim[0] // 64 or i == 0))
        if self.L[k][0] > 16000:   # shallow pyramid: decode every frame at 1/8 scale instead of at full size
            fr, pos, tw, th, W_, H_ = self.lev(k); a = np.full((H_ // 8 + th, W_ // 8 + tw, 3), 255, np.uint8)
            for (tx, ty), i in pos.items():
                t = dcframe(fr[i])[::8, ::8]
                a[ty * th // 8: ty * th // 8 + t.shape[0], tx * tw // 8: tx * tw // 8 + t.shape[1]] = t
            a = a[:H_ // 8, :W_ // 8]
        else: a = self.region(k, 0, 0, self.L[k][0], int(self.L[k][2].TotalPixelMatrixRows))
        return cv2.resize(a, (self.dim[0] // 64, self.dim[1] // 64), interpolation=cv2.INTER_AREA)
    def read(self, x, y, side):
        return self.region(0, x, y, side, side)


def tile(R, key):
    """identical selection rule to cscc_tiles.py"""
    mpp0 = R.mpp if 0.05 < R.mpp < 2 else 0.25
    th = R.thumb(); sx = R.dim[0] / th.shape[1]; sy = R.dim[1] / th.shape[0]
    hsv = cv2.cvtColor(th, cv2.COLOR_RGB2HSV); m = ((hsv[..., 1] > 20) & (hsv[..., 2] < 235) & (hsv[..., 2] > 40)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    side = T * MPP / mpp0; r = int(np.ceil(side / 2 / sx)) + 1
    frac = cv2.blur(m.astype(np.float32), (2 * r + 1, 2 * r + 1))
    ys, xs = np.nonzero((frac >= 0.6) & (m > 0))
    if len(xs) == 0: return 0, mpp0
    rng = np.random.default_rng(zlib.crc32(key.encode())); picked = []
    g = cv2.cvtColor(th, cv2.COLOR_RGB2GRAY).astype(np.float32); dens = cv2.blur(255 - g, (2 * r + 1, 2 * r + 1))
    sc = dens[ys, xs] + rng.normal(0, 5, len(xs))
    for i in np.argsort(-sc):
        cx, cy = xs[i] * sx, ys[i] * sy
        if all((cx - a) ** 2 + (cy - b) ** 2 > (1.0 * side) ** 2 for a, b in picked): picked.append((cx, cy))
        if len(picked) == K: break
    for k, (cx, cy) in enumerate(picked):
        im = R.read(int(cx - side / 2), int(cy - side / 2), int(side))
        cv2.imwrite(f'{OUT}/{key}__{k:02d}.png', cv2.resize(im, (T, T), interpolation=cv2.INTER_AREA)[..., ::-1])
    return len(picked), mpp0


def items():
    """(patient, slidekey, source, opener-arg) per slide"""
    L = []
    if DS == 'cptac':      # one directory per DICOM series: <PatientID>/<SeriesInstanceUID>/*.dcm
        for d in sorted(glob.glob(f'{E}/cptac_coad/dcm/*/*/')):
            fs = sorted(glob.glob(d + '*.dcm'), key=os.path.getsize)
            if fs: L.append((d.split('/')[-3], '%08x' % zlib.crc32(d.split('/')[-2].encode()), d, fs[-1]))
    elif DS == 'orionfull':
        for f in sorted(glob.glob(f'{E}/orion_full/he/**/*registered.ome.tif', recursive=True)):
            c = re.search(r'CRC\d+', f); L.append((c.group(0) if c else os.path.basename(f)[:12], 'HE', f, f))
    elif DS == 'impress':
        for f in sorted(glob.glob(f'{E}/impress/slides/*/*_HE.svs')):
            arm = 'H' if 'HER2' in f else 'T'; L.append((arm + os.path.basename(f).split('_')[0], 'HE', f, f))
    elif DS == 'hancock':  # slides stay inside the archives; one member at a time is unpacked, tiled and removed
        for z in sorted(glob.glob(f'{E}/hancock/WSI_PrimaryTumor_*.zip')):
            if 'Annotations' in z: continue
            site = os.path.basename(z)[len('WSI_PrimaryTumor_'):-4].replace('_', '')
            try:
                for n in zipfile.ZipFile(z).namelist():
                    if n.endswith('/') or n.lower().rsplit('.', 1)[-1] not in ('svs', 'tif', 'tiff', 'ndpi', 'mrxs'): continue
                    b = os.path.basename(n).rsplit('.', 1)[0]; d = re.search(r'(\d+)([^\d]*)$', b)   # PrimaryTumor_HE_036_a -> patient 036, block a
                    L.append((d.group(1) if d else b, site + re.sub(r'[^A-Za-z0-9]', '', d.group(2) if d else ''), f'{z}::{n}', (z, n)))
            except Exception as e:
                print('ZIP_ERR', z, e, flush=True)
    return L


def one(it):
    pat, sk, src, arg = it; key = f'{pat}__{sk}'; done = f'{OUT}/../done/{key}.txt'
    if os.path.exists(done): return it[:3] + tuple(open(done).read().split())
    tmp = None
    try:
        if DS == 'hancock':
            tmp = f'{E}/hancock/tmp_x/{key}'; os.makedirs(tmp, exist_ok=True)
            arg = zipfile.ZipFile(arg[0]).extract(arg[1], tmp)   # CRC-checked
        if DS == 'orionfull': R = TF(arg)
        else:
            try: R = OS(arg)
            except Exception:
                if DS != 'cptac': raise
                R = DC(src)
        n, mpp = tile(R, key); open(done, 'w').write(f'{n} {mpp:.4f} {R.mpp:.4f}')
        return it[:3] + (n, mpp, R.mpp)
    except Exception as e:
        return it[:3] + ('ERR', str(e)[-220:], '')
    finally:
        if tmp: shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    os.makedirs(f'{OUT}/../done', exist_ok=True); L = items(); print(DS, 'slides', len(L), flush=True)
    P = int(os.environ.get('P', 64)); P = min(P, {'orionfull': 6, 'hancock': 40}.get(DS, P)); rows = []
    with Pool(P, maxtasksperchild=4) as p:
        for k, r in enumerate(p.imap_unordered(one, L)):
            rows.append(r)
            if k % 50 == 0 or r[3] == 'ERR': print(k, r, flush=True)
    with open(f'{W}/datasets/{DS}/manifest.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['patient', 'slidekey', 'source', 'tiles', 'mpp_used', 'mpp_file']); w.writerows(rows)
    G = sorted(glob.glob(f'{OUT}/*.png')); open(f'{W}/datasets/{DS}/png05_list.txt', 'w').write('\n'.join(G) + '\n')
    print('slides', len(rows), 'errors', sum(r[3] == 'ERR' for r in rows), 'tiles', len(G), 'TILES_END')
