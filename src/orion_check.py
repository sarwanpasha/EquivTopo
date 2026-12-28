"""POST HOC (not pre-registered) check of the Orion result: are ring-enclosed H&E 'lymphocytes' leukocytes whose 3 um disc picks up
epithelial Pan-CK from their neighbours, or epithelial nuclei mis-typed as lymphocytes?  Marker means are recomputed inside the
VitaminP whole-cell mask and nucleus mask that contain the H&E centroid, next to the pre-registered 3 um disc."""
import io, os, numpy as np, pandas as pd, pyarrow.parquet as pq, tifffile
from multiprocessing import Pool
from scipy import ndimage
from scipy.stats import wilcoxon
from skimage.filters import threshold_otsu
from tcga_topofeat import complex_
from orion_analysis import regions_idx
E = '/path/to/scratch/equivTopo_ext/orion'; W = '/path/to/EquivTopo_work'; D = f'{W}/datasets/orion'
CH = ['Hoechst', 'CD45', 'CD8a', 'CD3e', 'E-cadherin', 'Pan-CK']; MK = CH[1:]


def one(r):
    try:
        name = f"{r['case']}__{r['id']}"; f = f'{D}/nuclei/{name}.npz'
        if not os.path.exists(f):
            return None
        z = np.load(f); pos = np.asarray(z['pos'], float); cls = np.asarray(z['cls'], int)
        if len(cls) < 50 or (cls == 1).sum() < 4:
            return None
        I = np.load(f'{D}/ifc/{name}.npz'); x = I['x'].astype(np.float32); mpp = float(I['mpp']); H, Wd = x.shape[1:]
        um = pos * 0.5; edges, tris = complex_(um)
        enc = np.zeros(len(cls), bool)
        for fill, rg in regions_idx(cls, edges, tris):
            enc[fill] = True
        px = um / mpp; iy = np.clip(np.round(px[:, 1]).astype(int), 0, H - 1); ix = np.clip(np.round(px[:, 0]).astype(int), 0, Wd - 1)
        d = pd.DataFrame({'case': r['case'], 'cls': cls, 'enc': enc})
        rr = 3.0 / mpp; k = int(rr) + 1; yy, xx = np.mgrid[-k:k + 1, -k:k + 1]; m = (yy ** 2 + xx ** 2) <= rr * rr
        cy = np.clip(iy[:, None] + yy[m][None], 0, H - 1); cx = np.clip(ix[:, None] + xx[m][None], 0, Wd - 1)
        v = x[:, cy, cx].mean(-1)
        for i, c in enumerate(CH):
            d['disc_' + c] = v[i]
        for tag, key in (('cell', 'inst_cell'), ('nuc', 'inst')):
            M = tifffile.imread(io.BytesIO(r[key])); ids = M[iy, ix]; d[tag + '_id'] = ids
            u = np.unique(ids[ids > 0])
            for i, c in enumerate(CH):
                mm = dict(zip(u, ndimage.mean(x[i], M, index=u))) if len(u) else {}
                d[f'{tag}_{c}'] = [mm.get(j, np.nan) for j in ids]
        return d
    except Exception as e:
        print('ERR', r.get('id'), str(e)[:100], flush=True); return None


def rows():
    for sp in ['train', 'val', 'test']:
        for b in pq.ParquetFile(f'{E}/{sp}.parquet').iter_batches(batch_size=16, columns=['id', 'case', 'inst', 'inst_cell']):
            yield from b.to_pylist()


if __name__ == '__main__':
    with Pool(int(os.environ.get('PT', '48'))) as p:
        R = [r for r in p.imap_unordered(one, rows(), chunksize=4) if r is not None]
    A = pd.concat(R, ignore_index=True)
    print('tiles', len(R), 'nuclei', len(A), 'cases', A.case.nunique())
    print('H&E centroid falls inside a VitaminP whole-cell mask: %.3f; inside a nucleus mask: %.3f' % ((A.cell_id > 0).mean(), (A.nuc_id > 0).mean()))
    G = {'enclosed lym': (A.cls == 2) & A.enc, 'non-enclosed lym': (A.cls == 2) & ~A.enc, 'epithelial': A.cls == 1, 'connective': A.cls == 5}
    for tag in ['disc', 'cell', 'nuc']:
        ok = A[f'{tag}_CD45'].notna()
        for c in MK:
            A[f'{tag}_{c}+'] = False
            for cs, g in A[ok].groupby('case'):
                lv = np.log1p(g[f'{tag}_{c}'].values); A.loc[g.index, f'{tag}_{c}+'] = lv > threshold_otsu(lv)
        print(f'==== measurement: {tag} (nuclei with a value: {int(ok.sum())})')
        for nm, g in G.items():
            s = A[g & ok]
            print(f'  {nm:17s} n={len(s):7d} ' + ' '.join(f"{c}+ {s[f'{tag}_{c}+'].mean():.3f}" for c in MK))
        for nm in ['enclosed lym', 'non-enclosed lym']:
            s = A[G[nm] & ok]; a = s[f'{tag}_CD45+']; b = s[f'{tag}_Pan-CK+']
            print(f'  {nm}: CD45+PanCK- {(a & ~b).mean():.3f} | CD45+PanCK+ {(a & b).mean():.3f} | CD45-PanCK+ {(~a & b).mean():.3f} | CD45-PanCK- {(~a & ~b).mean():.3f}')
        for c in ['CD8a', 'CD3e', 'CD45']:
            for sub, lab in ((ok, 'all lymphocyte-class'), (ok & A[f'{tag}_CD45+'], 'CD45+ lymphocyte-class only')):
                e = A[G['enclosed lym'] & sub].groupby('case')[f'{tag}_{c}+'].agg(['mean', 'size']); n = A[G['non-enclosed lym'] & sub].groupby('case')[f'{tag}_{c}+'].mean()
                j = e[e['size'] >= 5].join(n.rename('non'), how='inner')
                if len(j) >= 6 and c != 'CD45' or (c == 'CD45' and lab.startswith('all') and len(j) >= 6):
                    dlt = j['mean'] - j['non']
                    print(f"  V2-style {c}+ ({lab}): cases {len(j)} median enclosed {j['mean'].median():.3f} vs non {j['non'].median():.3f}; higher in {(dlt > 0).sum()}/{len(j)}; one-sided p(greater)={wilcoxon(dlt, alternative='greater').pvalue:.3g} p(less)={wilcoxon(dlt, alternative='less').pvalue:.3g}")
