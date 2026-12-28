"""Minimal working example (CPU, a few seconds, no downloads; needs numpy and scipy only).

Builds one synthetic 512 x 512 um tile with epithelial "glands" (rings of epithelial cells), some of which enclose a
lymphocyte and some a stromal cell, on a background of stroma and scattered lymphocytes.  It then runs the same code
that is used on real tiles:
  * tcga_topofeat.complex_   : Delaunay complex of the nuclei with edges <= 40 um
  * hole_fill.regions        : epithelial rings = regions of non-epithelial triangles fully enclosed by epithelial edges,
                               together with the cell types found inside each ring
and reports rings per 100 epithelial cells, split by what the ring contains.
If gudhi is installed, it also checks that the number of rings equals the number of H1 classes of the epithelial
indicator filtration that are born at 0 and die at 1 (the persistent-homology definition used in the paper).
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
sys.argv = [sys.argv[0], 'demo']                    # hole_fill reads the dataset name from argv at import time
from tcga_topofeat import complex_, indicator_betti  # noqa: E402
from hole_fill import regions                         # noqa: E402

EPI, LYM, CON = 1, 2, 5                              # Lizard classes used by the pipeline (after -1)
rng = np.random.default_rng(0)
pos, cls = [], []
centres = [(x, y) for x in (90, 250, 410) for y in (90, 250, 410)]
content = [LYM, LYM, LYM, LYM, CON, CON, CON, None, None]      # 4 rings with a lymphocyte, 3 with stroma, 2 solid nests
for (cx, cy), inside in zip(centres, content):
    n = 16; r = 28.0
    for k in range(n):                                # ring of epithelial cells, ~11 um apart
        a = 2 * np.pi * k / n
        pos.append((cx + r * np.cos(a) + rng.normal(0, 0.8), cy + r * np.sin(a) + rng.normal(0, 0.8))); cls.append(EPI)
    if inside is None:                                # solid nest: fill with epithelial cells -> no ring
        for rr, m in ((14.0, 8), (0.0, 1)):
            for k in range(m):
                a = 2 * np.pi * k / m
                pos.append((cx + rr * np.cos(a), cy + rr * np.sin(a))); cls.append(EPI)
    else:
        pos.append((cx + rng.normal(0, 2), cy + rng.normal(0, 2))); cls.append(inside)
while len(pos) < 9 * 17 + 420:                        # background: stroma with scattered lymphocytes, outside the glands
    p = rng.uniform(0, 512, 2)
    if all((p[0] - cx) ** 2 + (p[1] - cy) ** 2 > 40.0 ** 2 for cx, cy in centres):
        pos.append(tuple(p)); cls.append(LYM if rng.random() < 0.25 else CON)
pos = np.array(pos); cls = np.array(cls)

edges, tris = complex_(pos)
R = regions(cls, edges, tris)                         # list of rings; each ring = list of the classes of the cells inside it
n_epi = int((cls == EPI).sum())
with_lym = sum(1 for x in R if LYM in x)
single_lym = sum(1 for x in R if len(x) == 1 and x[0] == LYM)
single_con = sum(1 for x in R if len(x) == 1 and x[0] == CON)
print(f'cells {len(cls)} (epithelial {n_epi}), edges {len(edges)}, triangles {len(tris)}')
print(f'epithelial rings found: {len(R)}   (planted: 7 = 4 with a lymphocyte + 3 with a stromal cell; 2 solid nests give none)')
print(f'  rings containing a lymphocyte : {with_lym}   -> {100 * with_lym / n_epi:.2f} per 100 epithelial cells')
print(f'  single-lymphocyte rings       : {single_lym}')
print(f'  single-stromal-cell rings     : {single_con}')
assert len(R) == 7 and with_lym == 4 and single_con == 3, 'unexpected ring count'
try:
    import gudhi  # noqa: F401
    h0, h1 = indicator_betti(cls == EPI, edges, tris)
    print(f'persistent homology check (gudhi): H1 classes born at 0 and dying at 1 = {h1}  (equals rings: {h1 == len(R)})')
except ImportError:
    print('gudhi not installed: skipping the persistent-homology cross-check (pip install gudhi to enable it)')
print('OK')
