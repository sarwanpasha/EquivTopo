"""Breast IMC (Danenberg 2022): one-look replication of the lung enclosure result, no outcome used (prereg_fibre_breast.txt)."""
import sys, os, numpy as np, pandas as pd; from multiprocessing import Pool; from scipy.stats import ttest_1samp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fibre_test import fibre_z, lib
N = ['Epithelial', 'Endothelial', 'Lymphoid', 'Myeloid', 'Other']; RM, MD = float(os.environ.get('RMAX', 40)), float(os.environ.get('MAXD', 0))
LY = ['CD8^{+} T cells', 'B cells', 'CD4^{+} T cells', 'CD4^{+} T cells & APCs', 'CD38^{+} lymphocytes', 'T_{Reg} & T_{Ex}', 'CD57^{+}']; MY = ['Macrophages', 'Granulocytes', 'Macrophages & granulocytes']
def group(d): return np.select([d.is_epithelial == 1, d.cellPhenotype == 'Endothelial', d.cellPhenotype.isin(LY), d.cellPhenotype.isin(MY)], [0, 1, 2, 3], 4)
def one(a):
    im, pid, pos, c = a
    try: r = fibre_z(pos, c, 5, [0, 1], 99, 400, int(im), RM, MD); r.update(im=im, pid=pid); return r
    except Exception as e: return dict(im=im, err=str(e)[:100])
if __name__ == '__main__':
    lib(); d = pd.read_csv(sys.argv[1], usecols=['ImageNumber', 'metabric_id', 'cellPhenotype', 'is_epithelial', 'Location_Center_X', 'Location_Center_Y']); d['g'] = group(d)
    J = [(i, x.metabric_id.iloc[0], x[['Location_Center_X', 'Location_Center_Y']].values, x.g.values) for i, x in d.groupby('ImageNumber') if len(x) >= 200]
    with Pool(int(os.environ.get('P', 2))) as p: R = p.map(one, J, chunksize=1)
    bad = [r for r in R if 'err' in r]; R = [r for r in R if 'err' not in r]; pid = np.array([r['pid'] for r in R]); u = np.unique(pid)
    print('images', len(R), 'patients', len(u), 'failed', len(bad), bad[:2], '| labels changed', np.mean([r['changed'] for r in R]).round(3), '| groups', dict(zip(N, np.bincount(d.g, minlength=5))))
    pm = lambda k: np.stack([np.mean([r[k] for r, q in zip(R, pid == x) if q], 0) for x in u])   # one value per patient
    F, S, E, mF, mS = (pm(k) for k in ('Zf', 'Zs', 'E', 'mF', 'mS')); t = ttest_1samp(F[:, 0, 2], 0, alternative='greater')
    print(f'PRIMARY epithelium encloses lymphoid: mean z {F[:, 0, 2].mean():+.3f}, t={t.statistic:.2f}, one-sided p={t.pvalue:.3g}'); T = []
    for i in (0, 1):
        for j in range(5):
            if i != j: T.append((ttest_1samp(F[:, i, j], 0).pvalue, f'{N[i]} encloses {N[j]:11s} observed {E[:, i, j].mean():7.2f} | shuffle {mS[:, i, j].mean():7.2f} (z {S[:, i, j].mean():+.2f}) | contacts {mF[:, i, j].mean():7.2f} (z {F[:, i, j].mean():+.3f}, {100 * (F[:, i, j] > 0).mean():.0f}% > 0)'))
    o = np.argsort([a[0] for a in T]); adj = np.maximum.accumulate([min(1, T[k][0] * (len(T) - r)) for r, k in enumerate(o)])
    for r, k in enumerate(o): print(f'  {T[k][1]} Holm p={adj[r]:.3g}')
    print('FIBRE_DONE')
