"""Figure: epithelial rings (H1 classes of the epithelial sub-complex) and the cells that fill them.
Panels: example tiles from C2 (IFN-gamma) and C1 (wound-healing) patients, chosen as the tiles closest to the
median rate of lymphocyte-filled holes within the top / bottom quartile (not cherry-picked extremes).
usage: holes_fig.py <tcga|stad>"""
import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PolyCollection
from tcga_topofeat import complex_
DS = sys.argv[1] if len(sys.argv) > 1 else 'tcga'
W = '/path/to/EquivTopo_work'; D = f'{W}/datasets/{DS}'
T = pd.read_csv(f'{D}/holes_tiles.csv'); L = pd.read_csv(f'{D}/labels.tsv', sep='\t').set_index('patient')
T = T[T['n_epi'] >= 200].copy(); T['imm'] = T['patient'].map(L['immune'])
T['r'] = 100 * T['holes_with_lym'] / T['n_epi']
COL = {0: '#9e9e9e', 1: '#1f77b4', 2: '#d62728', 3: '#ff7f0e', 4: '#8c564b', 5: '#2ca02c', 6: '#e377c2'}
pick = []
for imm, q in (('C2', 0.75), ('C1', 0.25)):
    s = T[T['imm'] == imm]
    sub = s[s['r'] >= s['r'].quantile(q)] if imm == 'C2' else s[s['r'] <= s['r'].quantile(q)]
    med = sub['r'].median()
    pick += [(imm, t) for t in sub.iloc[(sub['r'] - med).abs().argsort()[:2]]['tile']]
fig, ax = plt.subplots(1, len(pick), figsize=(4.2 * len(pick), 4.4))
for a, (imm, tile) in zip(ax, pick):
    z = np.load(f'{D}/nuclei/{tile}.npz'); pos = np.asarray(z['pos'], float) * 0.5; cls = np.asarray(z['cls'], int)
    img = plt.imread(f'{D}/png05/{tile}.png')
    edges, tris = complex_(pos); m = cls == 1
    a.imshow(img, extent=(0, img.shape[1] * 0.5, img.shape[0] * 0.5, 0), alpha=0.55)
    ee = [(pos[u], pos[v]) for u, v in edges if m[u] and m[v]]
    a.add_collection(LineCollection(ee, colors='#1f77b4', linewidths=0.5, alpha=0.8))
    # shade every enclosed region (union of its non-epithelial triangles); same rule as hole_fill.regions
    Tn = [t for t in tris if not (m[t[0]] and m[t[1]] and m[t[2]])]
    polys = []
    e2t = {}
    for i, (p, q, r) in enumerate(Tn):
        for u, v in ((p, q), (q, r), (p, r)):
            e2t.setdefault((min(u, v), max(u, v)), []).append(i)
    par = list(range(len(Tn)))
    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for (u, v), ts in e2t.items():
        if not (m[u] and m[v]):
            for t in ts[1:]: par[f(t)] = f(ts[0])
    comp = {}
    for i in range(len(Tn)): comp.setdefault(f(i), []).append(i)
    for ts in comp.values():
        ok = all(not (not (m[u] and m[v]) and len(e2t[(min(u, v), max(u, v))]) == 1)
                 for i in ts for (u, v) in ((Tn[i][0], Tn[i][1]), (Tn[i][1], Tn[i][2]), (Tn[i][0], Tn[i][2])))
        if ok:
            verts = {x for i in ts for x in Tn[i] if not m[x]}
            lym = any(cls[x] == 2 for x in verts)
            for i in ts:
                polys.append((pos[list(Tn[i])], '#d62728' if lym else '#2ca02c'))
    if polys:
        a.add_collection(PolyCollection([p for p, _ in polys], facecolors=[c for _, c in polys], alpha=0.35, edgecolors='none'))
    for k in (1, 2, 5):
        s = cls == k
        a.scatter(pos[s, 0], pos[s, 1], s=3, c=COL[k], lw=0)
    r = T.set_index('tile').loc[tile]
    a.set_title(f"{imm}: {int(r['holes_with_lym'])} lym-filled / {int(r['n_holes'])} rings\n{int(r['n_epi'])} epithelial cells", fontsize=9)
    a.set_xlim(0, 512); a.set_ylim(512, 0); a.set_xticks([]); a.set_yticks([])
fig.suptitle('Epithelial rings (H$_1$ of the epithelial sub-complex); red = ring encloses a lymphocyte, green = other fillers', fontsize=10)
fig.tight_layout(); fig.savefig(f'figs/holes_{DS}.png', dpi=200); print('saved', pick)
