"""Lung IMC (Sorin 2023, Zenodo 7760826): labels exactly as in the HiGINE release (MIDA-group/HiGINE, scripts/download_IMC_data.py), then
composition, contact and enclosure blocks per patient. usage: lung_features.py <dir with LungData> <imc_5parts.csv> <out prefix>
Stops before any outcome comparison if the data do not look right."""
import sys, os, glob, numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.io import loadmat
from scipy.ndimage import center_of_mass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from enclosure import features
ROOT = [d for d, s, f in os.walk(sys.argv[1]) if 'LUAD_IMC_CellType' in s][0]; K100 = int(os.environ.get('NPERM', 100))
TYPES = sorted(x[0] for x in loadmat(sorted(glob.glob(ROOT + '/LUAD_IMC_CellType/LUAD_D*.mat'))[0])['allLabels'].squeeze())
TYPES = TYPES if 'NONE' in TYPES else TYPES + ['NONE']


def labels():
    d = pd.read_excel(ROOT + '/LUAD Clinical Data.xlsx'); d['ID'] = 1000 + d['Key'].str.replace('LUAD_D', '').astype(int)
    m = d['Survival or loss to follow-up (years)'] * 12; dead = d['Death (No: 0, Yes: 1)'] == 1; st = d['Stage (I-II: 0, III-IV:1)']
    keep = (m > 3) & ((m > 36) | dead) & st.notna(); print('clinical rows', len(d), 'eligible', int(keep.sum()))
    return pd.DataFrame({'key': d.Key, 'ID': d.ID, 'y': ((m <= 36) & dead).astype(int), 'stage': st, 'months': m, 'dead': dead.astype(int)})[keep].sort_values('ID')


def one(key):
    try:
        M = loadmat(f'{ROOT}/LUAD_IMC_Segmentation/{key}/nuclei_multiscale.mat')['nucleiOccupancyIndexed'].astype(int); n = M.max()
        pos = np.array(center_of_mass(M != 0, M, np.arange(1, n + 1))); ct = loadmat(f'{ROOT}/LUAD_IMC_CellType/{key}.mat')['cellTypes'].squeeze()
        cls = np.array([TYPES.index(x[0]) if len(x) else TYPES.index('NONE') for x in ct])
        if len(cls) != n: raise ValueError(f'{len(cls)} types for {n} cells')
        ok = ~np.isnan(pos[:, 0]); pos, cls = pos[ok], cls[ok]   # masks are 1 um per pixel
        f = features(pos, cls, len(TYPES), list(range(len(TYPES))), K100, seed=int(key[-3:])); f.update(key=key, n=len(cls)); return f
    except Exception as e: return dict(key=key, err=f'{type(e).__name__}: {str(e)[:80]}')


if __name__ == '__main__':
    L = labels(); P = pd.read_csv(sys.argv[2]).set_index('ID').part; print('types', TYPES)
    with Pool(int(os.environ.get('P', 2))) as p: R = p.map(one, list(L.key), chunksize=1)
    bad = [r for r in R if 'err' in r]; R = [r for r in R if 'err' not in r]; print('failed', len(bad), bad[:3]); L = L.set_index('key').loc[[r['key'] for r in R]]
    comp = np.stack([r['comp'] for r in R]); n = np.array([r['n'] for r in R]); ca, en = TYPES.index('Cancer'), TYPES.index('Endothelial cell')
    print('patients', len(R), 'events', int(L.y.sum()), 'median cells', np.median(n), 'mean cancer fraction', comp[:, ca].mean().round(3)); ZE = np.stack([r['ZE'] for r in R]); E = np.stack([r['E'] for r in R])
    print('patients with any cancer-walled region', int((E[:, ca, -1] > 0).sum()), 'endothelial-walled', int((E[:, en, -1] > 0).sum()), '| in published folds', int(L.ID.isin(P.index).sum()), 'of', len(P))
    gates = {'processed>=95%': len(R) >= .95 * (len(R) + len(bad)), 'cells>=500': np.median(n) >= 500, 'cancer fraction 0.1-0.9': .1 < comp[:, ca].mean() < .9, 'published ids present>=98%': P.index.isin(L.ID).mean() >= .98}
    print('gates', gates); 
    if not all(gates.values()): sys.exit('GATE_FAILED: no outcome comparison made')
    b = dict(pid=L.ID.values, y=L.y.values, months=L.months.values, dead=L.dead.values, part=L.ID.map(P).fillna(-1).values, stage=L.stage.values[:, None], comp=np.log(comp + 1e-3), ZC=np.stack([r['ZC'] for r in R]), types=np.array(TYPES))
    np.savez(sys.argv[3] + '_primary.npz', ZE=ZE[:, [ca, en]], **b); np.savez(sys.argv[3] + '_allwalls.npz', ZE=ZE, **b); print('FEATURES_OK')
