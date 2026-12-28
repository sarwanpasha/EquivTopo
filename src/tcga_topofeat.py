# Interpretable, cell-type-resolved topology features for TCGA tiles (no learning, fixed definitions).
# For each tile (nuclei at 0.5 um/px from HoVer-NeXt, Lizard classes) we build the Delaunay complex with edges <= 40 um
# and, for each cell type t, the indicator lower-star filtration f_t(v) = 0 if type(v)==t else 1.
#   H0 points born at 0 and dying at 1  = connected clusters of type-t cells (components of the type-t subcomplex)
#   H1 points born at 0 and dying at 1  = holes enclosed by type-t cells and filled by other cells
#                                        (epithelium: gland lumens/nests; lymphocytes: immune rings; stroma: stromal loops)
# Plus composition and mixing features. Patient-level features = mean over the patient's tiles.
# Output: W/datasets/tcga/topofeat_tiles.csv and topofeat_patients.csv
import os, sys, glob, numpy as np
from multiprocessing import Pool
from scipy.spatial import Delaunay, cKDTree

W = '/path/to/EquivTopo_work'
D = f'{W}/datasets/tcga'
RMAX = 40.0
TYPES = {1: 'epi', 2: 'lym', 3: 'pla', 5: 'con'}      # Lizard cls-1: 0 neu,1 epi,2 lym,3 pla,4 eos,5 con,6 mit


def _pin():
    import multiprocessing as mp
    i = (mp.current_process()._identity or (1,))[0] - 1
    os.sched_setaffinity(0, {i % os.cpu_count()})


def complex_(pos):
    tri = Delaunay(pos).simplices
    L = lambda a, b: np.linalg.norm(pos[a] - pos[b], axis=1)
    ok = (L(tri[:, 0], tri[:, 1]) <= RMAX) & (L(tri[:, 1], tri[:, 2]) <= RMAX) & (L(tri[:, 0], tri[:, 2]) <= RMAX)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]); e.sort(1); e = np.unique(e, axis=0)
    e = e[L(e[:, 0], e[:, 1]) <= RMAX]
    return e, tri[ok]


def indicator_betti(mask, edges, tris):
    """For f = 0 on mask, 1 elsewhere: (#components of mask-subcomplex that die at 1, #H1 classes born at 0 dying at 1).
    Sublevel set at 0 = full subcomplex K0 on mask vertices. beta0(K0) and beta1(K0) via Euler + union-find.
    Classes born at 0 that persist to infinity in the whole complex are excluded (one global component; holes of K
    itself, i.e. outside-r_max gaps, are excluded by subtracting beta1 of K)."""
    import gudhi
    n = len(mask)
    st = gudhi.SimplexTree()
    for v in range(n):
        st.insert([v], 0.0 if mask[v] else 1.0)
    for a, b in edges:
        st.insert([int(a), int(b)], 0.0 if (mask[a] and mask[b]) else 1.0)
    for a, b, c in tris:
        st.insert([int(a), int(b), int(c)], 0.0 if (mask[a] and mask[b] and mask[c]) else 1.0)
    st.make_filtration_non_decreasing()
    st.compute_persistence(persistence_dim_max=True)
    h0 = sum(1 for d, (b, de) in st.persistence() if d == 0 and b == 0.0 and de == 1.0)
    h1 = sum(1 for d, (b, de) in st.persistence() if d == 1 and b == 0.0 and de == 1.0)
    return h0, h1


def one(f):
    try:
        z = np.load(f)
        pos = np.asarray(z['pos'], float) * 0.5          # um
        cls = np.asarray(z['cls'], int)
        if len(cls) < 50:
            return None
        edges, tris = complex_(pos)
        r = dict(tile=str(z['name']), patient=str(z['group']), n=len(cls))
        area = 512.0 * 512.0 / 1e6                        # mm^2 per tile
        for k, nm in TYPES.items():
            m = cls == k
            r[f'frac_{nm}'] = float(m.mean())
            if m.sum() >= 3:
                h0, h1 = indicator_betti(m, edges, tris)
            else:
                h0, h1 = 0, 0
            r[f'h0_{nm}'] = h0 / area; r[f'h1_{nm}'] = h1 / area
            r[f'h1_per100_{nm}'] = 100.0 * h1 / max(1, m.sum())
        # mixing / infiltration (non-topological controls)
        epi, lym = pos[cls == 1], pos[cls == 2]
        if len(epi) > 5 and len(lym) > 5:
            dl, _ = cKDTree(epi).query(lym)
            r['lym_within20_epi'] = float((dl <= 20).mean())   # intraepithelial-ish lymphocytes
            r['lym_epi_meandist'] = float(dl.mean())
        else:
            r['lym_within20_epi'] = np.nan; r['lym_epi_meandist'] = np.nan
        r['density'] = len(cls) / area
        return r
    except Exception as e:
        return dict(tile=os.path.basename(f), error=str(e)[:100])


if __name__ == '__main__':
    import pandas as pd
    fs = sorted(glob.glob(f'{D}/nuclei/*.npz'))
    with Pool(int(os.environ.get('P', 128)), initializer=_pin) as p:
        R = [r for r in p.imap_unordered(one, fs, chunksize=4) if r]
    T = pd.DataFrame(R)
    print('tiles', len(T), 'errors', int(T['error'].notna().sum()) if 'error' in T else 0)
    if 'error' in T:
        print(T[T['error'].notna()].head(3).to_string()); T = T[T['error'].isna()].drop(columns='error')
    T.to_csv(f'{D}/topofeat_tiles.csv', index=False)
    P = T.drop(columns=['tile']).groupby('patient').mean(numeric_only=True)
    P['n_tiles'] = T.groupby('patient').size()
    P.to_csv(f'{D}/topofeat_patients.csv')
    print('patients', len(P)); print(P.describe().T[['mean', 'std']].round(3).to_string())
