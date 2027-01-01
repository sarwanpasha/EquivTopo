"""(1) agreement with the reference implementation, (2) zero mean under random labelling at any composition,
(3) a planted case: closed versus opened walls with the same positions and composition."""
import sys, re, time, numpy as np; sys.path.insert(0, 'src')
from enclosure import *
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
src = open('src/hole_fill.py').read(); ns = {}; exec(src[src.index('def regions('):src.index('def one(')], ns); regions = ns['regions']
rng = np.random.default_rng(0)
def pts(n, side=300.): 
    p = rng.uniform(0, side, (n * 3, 2)); keep = []
    for q in p:
        if all((q - p[k]) @ (q - p[k]) > 36 for k in keep): keep.append(np.flatnonzero((p == q).all(1))[0])
        if len(keep) == n: break
    return p[keep]
bad = 0
for _ in range(150):
    pos = rng.uniform(0, 300, (int(rng.integers(50, 400)), 2)); cls = rng.choice(4, len(pos), p=rng.dirichlet([2, 2, 1, 1]))
    if (cls == 1).sum() < 4: continue
    cx = complex_(pos); r, v, n = enclosed(cls == 1, cx); ref = regions(cls, [tuple(x) for x in cx[1]], [tuple(x) for x in cx[0]])
    bad += sorted(tuple(sorted(cls[v[r == i]])) for i in range(n)) != sorted(tuple(sorted(x)) for x in ref)
print('disagreements with reference in 150 random graphs:', bad)
for p in ([.7, .2, .1], [.4, .5, .1], [.2, .3, .5]):
    Z = [features(q := rng.uniform(0, 400, (600, 2)), rng.choice(3, 600, p=p), 3, [0, 1, 2], 40, i) for i in range(300)]
    a = np.stack([z['ZE'] for z in Z]); k = (np.stack([z['E'] for z in Z]) > 0).sum(0) >= 20   # a t statistic needs more than a few rings
    print('random labels, composition', p, 'mean ZE max|t|', round(float(np.abs(a.mean(0)[k] / (a.std(0)[k] / 300 ** .5)).max()), 2), 'over', int(k.sum()), 'entries')
def planted(closed, big):
    pos = pts(900 if big else 500, 420. if big else 300.); cx = complex_(pos); n = len(pos); cls = np.where(rng.random(n) < .12, 1, 0); nb = {i: set() for i in range(n)}
    for a, b in cx[1]: nb[a].add(b); nb[b].add(a)
    if big:   # large lumina: everything inside is type 2, the wall is the ring of its outer neighbours
        cen = [np.argmin(((pos - c) ** 2).sum(1)) for c in ([110, 110], [310, 110], [110, 310], [310, 310])]
        for c in cen:
            ins = set(np.flatnonzero(((pos - pos[c]) ** 2).sum(1) < 45 ** 2)); wall = set().union(*(nb[i] for i in ins)) - ins
            cls[list(ins)] = 2; cls[list(wall)] = 1
            if not closed:
                w = rng.choice(list(wall)); far = rng.choice(np.flatnonzero(cls == 0)); cls[w], cls[far] = 0, 1
    else:
        for c in rng.choice(n, 9, replace=False):
            ring = list(nb[c] - {c}); cls[c] = 2; cls[ring] = 1
            if not closed:
                w = rng.choice(ring); far = rng.choice(np.flatnonzero(cls == 0)); cls[w], cls[far] = 0, 1
    return pos, cls
for big in (False, True):
    y = np.arange(160) % 2; F = [features(*planted(bool(k), big), 3, [0, 1, 2], 40, i) for i, k in enumerate(y)]
    for nm in ('comp', 'ZC', 'ZE'):
        X = np.stack([f[nm].ravel() for f in F]); X = (X - X.mean(0)) / (X.std(0) + 1e-9)
        print('large lumina' if big else 'single-cell rings', '| closed vs opened walls |', nm, 'AUC', round(cross_val_score(LogisticRegression(C=.1, max_iter=2000), X, y, cv=5, scoring='roc_auc').mean(), 3))
