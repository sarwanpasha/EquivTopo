"""Are cells that look enclosed on a section also enclosed in the volume?
2D: a non-wall cell is enclosed when its cluster of Delaunay-adjacent non-wall cells on the section never reaches the section border.
3D: the same definition on the 3D Delaunay graph (edges <= rmax). Each cluster also gets a size, so border-censored small clusters can
be reported as undetermined instead of open.  Non-wall clusters are site-percolation clusters of the Delaunay graph, hence the
thresholds: wall fraction 1/2 in 2D, 1 - 0.145 = 0.855 in 3D (random mixing, Poisson points)."""
import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

def graph(x, rmax=40.):
    s = Delaunay(x).simplices; k = s.shape[1]; e = np.concatenate([s[:, [i, j]] for i in range(k) for j in range(i + 1, k)]); e.sort(1)
    e = np.unique(e, axis=0); return e[np.linalg.norm(x[e[:, 0]] - x[e[:, 1]], axis=1) <= rmax]

def clusters(x, wall, border, rmax=40., e=None):
    """state per cell: -1 wall, 0 enclosed, 1 reaches the border; and cluster size (number of non-wall cells)"""
    e = graph(x, rmax) if e is None else e; n = len(x); k = ~wall[e[:, 0]] & ~wall[e[:, 1]]
    l = connected_components(coo_matrix((np.ones(k.sum()), (e[k, 0], e[k, 1])), shape=(n, n)), directed=False)[1]
    size = np.bincount(l, minlength=l.max() + 1); out = np.bincount(l, border & ~wall, l.max() + 1) > 0
    return np.where(wall, -1, out[l].astype(int)), size[l]

def verdict(s3, size, small=20): return np.where(s3 == 0, 'sealed', np.where(size < small, 'undetermined', 'open'))
