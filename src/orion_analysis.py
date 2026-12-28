"""prereg_external.txt (1): protein-level check of H&E-defined epithelial rings on Orion-CRC (same-section IF).
Nuclei/types from H&E only (HoVer-NeXt Lizard).  Marker intensity = mean IF in a 3 um disc at the nucleus centroid;
positive = above the Otsu threshold of log intensity over all nuclei of the case."""
import glob, os, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.stats import wilcoxon
from skimage.filters import threshold_otsu
from tcga_topofeat import complex_
W = '/path/to/EquivTopo_work'; D = f'{W}/datasets/orion'
CH = ['Hoechst', 'CD45', 'CD8a', 'CD3e', 'E-cadherin', 'Pan-CK']


def regions_idx(cls, edges, tris, epi=1):
    """hole_fill.regions verbatim, but returning vertex indices: (filler ids, ring-forming epithelial ids) per enclosed region."""
    m = cls == epi
    T = [t for t in tris if not (m[t[0]] and m[t[1]] and m[t[2]])]
    e2t = {}
    for i, (a, b, c) in enumerate(T):
        for u, v in ((a, b), (b, c), (a, c)):
            e2t.setdefault((min(u, v), max(u, v)), []).append(i)
    parent = list(range(len(T)))

    def f(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for (u, v), ts in e2t.items():
        if not (m[u] and m[v]):
            for t in ts[1:]:
                parent[f(t)] = f(ts[0])
    comp = {}
    for i in range(len(T)):
        comp.setdefault(f(i), []).append(i)
    out = []
    for ts in comp.values():
        ok = True; verts = set()
        for i in ts:
            a, b, c = T[i]; verts.update((a, b, c))
            for u, v in ((a, b), (b, c), (a, c)):
                k = (min(u, v), max(u, v))
                if not (m[u] and m[v]) and len(e2t[k]) == 1:
                    ok = False
        if ok:
            out.append(([x for x in verts if not m[x]], [x for x in verts if m[x]]))
    return out


def one(f):
    try:
        z = np.load(f); name = str(z['name']); pos = np.asarray(z['pos'], float); cls = np.asarray(z['cls'], int)
        if len(cls) < 50 or (cls == 1).sum() < 4:   # same eligibility rule as hole_fill.one
            return None
        I = np.load(f'{D}/ifc/{name}.npz'); x = I['x'].astype(np.float32); mpp = float(I['mpp'])
        um = pos * 0.5; edges, tris = complex_(um)
        enc = np.zeros(len(cls), bool); ring = np.zeros(len(cls), bool); single = np.zeros(len(cls), bool)
        for fill, rg in regions_idx(cls, edges, tris):
            enc[fill] = True; ring[rg] = True
            if len(fill) == 1:
                single[fill] = True
        px = um / mpp; r = 3.0 / mpp; k = int(r) + 1
        yy, xx = np.mgrid[-k:k + 1, -k:k + 1]; m = (yy ** 2 + xx ** 2) <= r * r; dy = yy[m]; dx = xx[m]
        H, Wd = x.shape[1:]
        cy = np.clip(np.round(px[:, 1]).astype(int)[:, None] + dy[None], 0, H - 1)
        cx = np.clip(np.round(px[:, 0]).astype(int)[:, None] + dx[None], 0, Wd - 1)
        val = x[:, cy, cx].mean(-1)
        d = pd.DataFrame({'case': str(z['group']), 'tile': name, 'cls': cls, 'enc': enc, 'ring': ring, 'single': single})
        for i, c in enumerate(CH):
            d[c] = val[i]
        return d
    except Exception as e:
        print('ERR', os.path.basename(f), str(e)[:120], flush=True); return None


def boot(d, fn, B=2000, seed=0):
    rng = np.random.default_rng(seed); cs = d['case'].unique(); g = {c: x for c, x in d.groupby('case')}; v = []
    for _ in range(B):
        s = pd.concat([g[c] for c in rng.choice(cs, len(cs))]); v.append(fn(s))
    return np.nanpercentile(v, [2.5, 97.5])


if __name__ == '__main__':
    fs = sorted(glob.glob(f'{D}/nuclei/*.npz'))
    with Pool(int(os.environ.get('P', '64'))) as p:
        R = [r for r in p.imap_unordered(one, fs, chunksize=8) if r is not None]
    A = pd.concat(R, ignore_index=True)
    print('tiles total', len(fs), 'eligible', len(R), 'cases', A['case'].nunique(), 'nuclei', len(A))
    print('class counts (0 oth,1 epi,2 lym,3 pla,4 neu,5 con,6 eos):', A['cls'].value_counts().sort_index().to_dict())
    for c in CH[1:]:
        A[c + '+'] = False
        for cs, g in A.groupby('case'):
            lv = np.log1p(g[c].values); A.loc[g.index, c + '+'] = lv > threshold_otsu(lv)
    A.drop(columns=CH).to_parquet(f'{D}/orion_cells.parquet')
    lym = A[A.cls == 2]; el = lym[lym.enc]; nl = lym[~lym.enc]
    print(f'lymphocyte-class cells {len(lym)}; ring-enclosed {len(el)} ({len(el[el.single])} in single-cell rings); cases with >=1 enclosed {el.case.nunique()}')
    print('== V1: marker-positive fraction, ring-enclosed H&E lymphocytes vs all nuclei (case-clustered bootstrap 95% CI)')
    for c in ['CD3e+', 'CD8a+', 'CD45+', 'Pan-CK+']:
        ci = boot(A[['case', 'cls', 'enc', c]], lambda s: s[(s.cls == 2) & s.enc][c].mean())
        ci0 = boot(A[['case', 'cls', 'enc', c]], lambda s: s[c].mean(), B=300)
        print(f'  {c:9s} enclosed lym {el[c].mean():.3f} [{ci[0]:.3f},{ci[1]:.3f}] | single-cell-ring lym {el[el.single][c].mean():.3f} | non-enclosed lym {nl[c].mean():.3f} | all nuclei {A[c].mean():.3f} [{ci0[0]:.3f},{ci0[1]:.3f}]')
    print('== V2 (primary): CD8a+ fraction among enclosed vs non-enclosed lymphocyte-class cells, per case, one-sided paired Wilcoxon')
    for c in ['CD8a+', 'CD3e+']:
        for mn in [1, 5, 20]:
            a = el.groupby('case')[c].agg(['mean', 'size']); b = nl.groupby('case')[c].mean()
            j = a[a['size'] >= mn].join(b.rename('non'), how='inner')
            if len(j) >= 6:
                w = wilcoxon(j['mean'] - j['non'], alternative='greater')
                print(f"  {c} min_enclosed>={mn}: cases {len(j)} median enclosed {j['mean'].median():.3f} vs non-enclosed {j['non'].median():.3f}; higher in {(j['mean'] > j['non']).sum()}/{len(j)}; p={w.pvalue:.3g}")
    print('== V3: ring-forming epithelial cells vs other classes, Pan-CK / E-cadherin positive fraction')
    for c in ['Pan-CK+', 'E-cadherin+']:
        print(f'  {c:12s} ring epithelial {A[(A.cls == 1) & A.ring][c].mean():.3f} | other epithelial {A[(A.cls == 1) & ~A.ring][c].mean():.3f} | non-epithelial {A[A.cls != 1][c].mean():.3f}')
