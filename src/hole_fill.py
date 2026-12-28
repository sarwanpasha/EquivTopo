"""Hole-filler decomposition of epithelial H1 classes.
In the Delaunay complex K (edges <= 40 um) let K_epi be the subcomplex spanned by epithelial cells.
An epithelial H1 class born at 0 and killed at 1 in the indicator lower-star filtration is a ring of
epithelial cells whose interior is filled only once non-epithelial cells enter.  In the plane these
classes correspond to the connected regions of non-epithelial triangles that are completely enclosed by
epithelial edges.  For every such enclosed region we record the cell types inside it (the "fillers").
usage: hole_fill.py <tcga|stad>   ->  W/datasets/<ds>/holes_tiles.csv
"""
import os, sys, glob
import numpy as np
from multiprocessing import Pool
DS = sys.argv[1]
W = '/path/to/EquivTopo_work'; D = f'{W}/datasets/{DS}'
from tcga_topofeat import complex_, indicator_betti, _pin
NAMES = {0: 'oth', 1: 'epi', 2: 'lym', 3: 'pla', 4: 'neu', 5: 'con', 6: 'eos'}


def regions(cls, edges, tris, epi=1):
    """connected components of non-epithelial triangles (adjacent through a non-epi-epi edge);
    keep components whose every boundary edge is an epithelial edge."""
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
                    ok = False   # region leaks to the outer boundary of K (not enclosed by epithelium)
        if ok:
            fill = [cls[x] for x in verts if not m[x]]
            out.append(fill)
    return out


def one(f):
    try:
        z = np.load(f)
        pos = np.asarray(z['pos'], float) * 0.5
        cls = np.asarray(z['cls'], int)
        if len(cls) < 50 or (cls == 1).sum() < 4:
            return None
        edges, tris = complex_(pos)
        R = regions(cls, edges, tris)
        h0, h1 = indicator_betti(cls == 1, edges, tris)
        r = dict(tile=str(z['name']), patient=str(z['group']), n=len(cls), n_epi=int((cls == 1).sum()),
                 h1_epi=h1, n_holes=len(R))
        sizes = np.array([len(x) for x in R]) if R else np.zeros(0)
        r['hole_size_mean'] = float(sizes.mean()) if len(sizes) else np.nan
        r['holes_single'] = int((sizes == 1).sum())
        r['holes_small'] = int((sizes <= 3).sum()); r['holes_large'] = int((sizes > 3).sum())
        r['holes_small_lym'] = int(sum(1 for x in R if len(x) <= 3 and 2 in x))
        r['holes_large_lym'] = int(sum(1 for x in R if len(x) > 3 and 2 in x))
        r['holes_single_lym'] = int(sum(1 for x in R if len(x) == 1 and x[0] == 2))
        r['holes_single_con'] = int(sum(1 for x in R if len(x) == 1 and x[0] == 5))
        for k, nm in NAMES.items():
            if k == 1:
                continue
            r[f'holes_with_{nm}'] = int(sum(1 for x in R if k in x))
            r[f'holes_only_{nm}'] = int(sum(1 for x in R if len(x) and all(c == k for c in x)))
            r[f'fill_{nm}'] = int(sum(sum(1 for c in x if c == k) for x in R))
            r[f'n_{nm}'] = int((cls == k).sum())
        return r
    except Exception as e:
        return dict(tile=os.path.basename(f), error=str(e)[:100])


if __name__ == '__main__':
    import pandas as pd
    fs = sorted(glob.glob(f'{D}/nuclei/*.npz'))
    with Pool(int(os.environ.get('P', '128')), initializer=_pin) as p:
        R = [r for r in p.imap_unordered(one, fs, chunksize=4) if r]
    T = pd.DataFrame(R)
    print('tiles', len(T), 'errors', int(T['error'].notna().sum()) if 'error' in T else 0)
    T.to_csv(f'{D}/holes_tiles.csv', index=False)
    ok = T[T.get('error').isna()] if 'error' in T else T
    print('n_holes vs h1_epi: corr', np.corrcoef(ok['n_holes'], ok['h1_epi'])[0, 1],
          'exact match frac', float((ok['n_holes'] == ok['h1_epi']).mean()))
