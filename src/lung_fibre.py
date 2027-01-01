"""Lung IMC, no outcome used: is enclosure beyond what pairwise contacts explain? (prereg_fibre.txt)"""
import sys, os, glob, numpy as np; from multiprocessing import Pool; from scipy.io import loadmat; from scipy.ndimage import center_of_mass; from scipy.stats import ttest_1samp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from fibre_test import fibre_z, lib
ROOT = [d for d, s, f in os.walk(sys.argv[1]) if 'LUAD_IMC_CellType' in s][0]; N = ['Cancer', 'Endothelial', 'Lymphoid', 'Myeloid', 'Other']
G = {'Cancer': 0, 'Endothelial cell': 1, 'B cell': 2, 'NK cell': 2, 'T other': 2, 'Tc': 2, 'Th': 2, 'Treg': 2, 'Alt MAC': 3, 'Cl MAC': 3, 'Cl Mo': 3, 'DCs cell': 3, 'Int Mo': 3, 'Mast cell': 3, 'Neutrophils': 3, 'Non-Cl Mo': 3}
RM, MD = float(os.environ.get('RMAX', 40)), float(os.environ.get('MAXD', 0))
def one(key):
    try:
        M = loadmat(f'{ROOT}/LUAD_IMC_Segmentation/{key}/nuclei_multiscale.mat')['nucleiOccupancyIndexed'].astype(int)
        pos = np.array(center_of_mass(M != 0, M, np.arange(1, M.max() + 1))); c = np.array([G.get(x[0], 4) if len(x) else 4 for x in loadmat(f'{ROOT}/LUAD_IMC_CellType/{key}.mat')['cellTypes'].squeeze()])
        ok = ~np.isnan(pos[:, 0]); r = fibre_z(pos[ok], c[ok], 5, [0, 1], 99, 400, int(key[-3:]), RM, MD); r['key'] = key; return r
    except Exception as e: return dict(key=key, err=str(e)[:100])
if __name__ == '__main__':
    lib(); keys = sorted(os.path.basename(f)[:-4] for f in glob.glob(ROOT + '/LUAD_IMC_CellType/LUAD_D*.mat'))
    with Pool(int(os.environ.get('P', 2))) as p: R = p.map(one, keys, chunksize=1)
    bad = [r for r in R if 'err' in r]; R = [r for r in R if 'err' not in r]; print('tumours', len(R), 'failed', len(bad), bad[:2], '| mean fraction of labels changed by the chain', np.mean([r['changed'] for r in R]).round(3))
    s = lambda k: np.stack([r[k] for r in R]); T = []
    for i, w in enumerate(N[:2]):
        for j, b in enumerate(N):
            if i != j: zf, zs = s('Zf')[:, i, j], s('Zs')[:, i, j]; T.append((ttest_1samp(zf, 0).pvalue, f"{w} encloses {b:11s} observed {s('E')[:, i, j].mean():8.2f} | shuffle expects {s('mS')[:, i, j].mean():8.2f} (mean z {zs.mean():+.2f}) | contacts expect {s('mF')[:, i, j].mean():8.2f} (mean z {zf.mean():+.3f}, {100 * (zf > 0).mean():.0f}% of tumours > 0)"))
    o = np.argsort([t[0] for t in T]); adj = np.maximum.accumulate([min(1, T[k][0] * (len(T) - r)) for r, k in enumerate(o)])
    for r, k in enumerate(o): print(f'  {T[k][1]} Holm p={adj[r]:.3g}')
    np.savez(sys.argv[2], keys=[r['key'] for r in R], **{k: s(k) for k in ('E', 'mF', 'mS', 'Zf', 'Zs')}); print('FIBRE_DONE')
