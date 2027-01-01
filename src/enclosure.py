"""Composition-free enclosure matrix of a typed cell graph.
E[A,B] = number of enclosed regions bounded by A-cells (degree-1 classes of the A-subcomplex of the Delaunay complex, edges <= rmax)
that contain at least one B-cell.  Z[A,B] standardises E against random relabelling of the SAME positions with the SAME type counts, so
under random labelling E|Z has mean zero for every composition and every set of positions.  The edge-contact matrix is standardised in
the same way and is the control that any enclosure result has to beat."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import Delaunay


def complex_(pos, rmax=40.0):
    """returns triangles (m,3), unique edges (k,2), triangle->edge ids (m,3), number of triangles on each edge"""
    tri = Delaunay(pos).simplices; d = lambda a, b: np.linalg.norm(pos[a] - pos[b], axis=1)
    alle = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]]); alle.sort(1)
    e = np.unique(alle, axis=0); e = e[d(e[:, 0], e[:, 1]) <= rmax]
    tri = tri[(d(tri[:, 0], tri[:, 1]) <= rmax) & (d(tri[:, 1], tri[:, 2]) <= rmax) & (d(tri[:, 0], tri[:, 2]) <= rmax)]
    n = len(pos); key = e[:, 0].astype(np.int64) * n + e[:, 1]
    te = np.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]], 1); te = np.sort(te, 2)
    T2E = np.searchsorted(key, te[..., 0].astype(np.int64) * n + te[..., 1])
    return tri, e, T2E, np.bincount(T2E.ravel(), minlength=len(e))


def enclosed(isA, cx):
    """(region id per listed (region, vertex) pair, vertex) for the regions of non-A triangles completely bounded by A-A edges"""
    tri, e, T2E, cnt = cx; out = ~(isA[tri].all(1)); idx = np.flatnonzero(out)
    if not len(idx): return np.zeros(0, int), np.zeros(0, int), 0
    wall = isA[e[:, 0]] & isA[e[:, 1]]; m = len(idx); te = T2E[idx]; t = np.repeat(np.arange(m), 3); ed = te.ravel(); free = ~wall[ed]
    # bipartite graph triangle -- non-wall edge: components are the regions
    g = coo_matrix((np.ones(free.sum()), (t[free], m + ed[free])), shape=(m + len(e), m + len(e)))
    lab = connected_components(g, directed=False)[1][:m]
    leak = np.unique(lab[t[free & (cnt[ed] == 1)]])
    ok = ~np.isin(lab, leak); lab = lab[ok]; v = tri[idx[ok]]
    if not len(lab): return np.zeros(0, int), np.zeros(0, int), 0
    u, r = np.unique(lab, return_inverse=True); r = np.repeat(r, 3); v = v.ravel(); k = ~isA[v]
    p = np.unique(np.stack([r[k], v[k]], 1), axis=0)
    return p[:, 0], p[:, 1], len(u)


def raw(cls, K, cx, walls):
    """enclosure counts (len(walls), K+1; last column = all regions) and symmetric contact counts (K,K)"""
    e = cx[1]; C = np.zeros((K, K)); np.add.at(C, (cls[e[:, 0]], cls[e[:, 1]]), 1); C = C + C.T
    E = np.zeros((len(walls), K + 1))
    for i, A in enumerate(walls):
        if (cls == A).sum() < 4: continue
        r, v, n = enclosed(cls == A, cx); E[i, K] = n
        if n:
            q = np.unique(np.stack([r, cls[v]], 1), axis=0); E[i, :K] = np.bincount(q[:, 1], minlength=K)
    return E, C


def features(pos, cls, K, walls, n_perm=100, seed=0, rmax=40.0):
    cx = complex_(pos, rmax); E, C = raw(cls, K, cx, walls); rng = np.random.default_rng(seed)
    P = [raw(rng.permutation(cls), K, cx, walls) for _ in range(n_perm)]
    PE = np.stack([p[0] for p in P]); PC = np.stack([p[1] for p in P])
    # observed and relabelled statistics are exchangeable under random labelling; pooling them makes E[Z]=0 exact for any n_perm
    def z(o, p):
        q = np.concatenate([o[None], p]); return (o - q.mean(0)) / np.sqrt(q.var(0) + 1.0)   # +1 keeps rare pairs bounded
    return dict(E=E, C=C, ZE=z(E, PE), ZC=z(C, PC), comp=np.bincount(cls, minlength=K) / len(cls))
