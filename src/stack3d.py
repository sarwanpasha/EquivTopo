"""Enclosure in a stack of serial sections. Nodes are cell profiles. Links inside a section: Delaunay, <= rmax.
Links between neighbouring sections: lateral distance <= link (profiles that overlap)."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from section3d import graph
def stack_edges(xy, lay, rmax=40., link=6.):
    """returns in-section edges, between-section edges (global indices). Missing layers are not bridged."""
    I=[]; B=[]; L=np.unique(lay); idx={k:np.flatnonzero(lay==k) for k in L}
    for k in L:
        i=idx[k]; I.append(i[graph(xy[i],rmax)])
        if k+1 in idx:
            j=idx[k+1]; p=cKDTree(xy[i]).query_ball_tree(cKDTree(xy[j]),link); n=[len(a) for a in p]
            if sum(n): B.append(np.c_[np.repeat(i,n),j[np.concatenate([a for a in p if a]).astype(int)]])
    return np.concatenate(I),(np.concatenate(B) if B else np.zeros((0,2),int))
def comp(e,w,n):
    k=~w[e[:,0]]&~w[e[:,1]]; l=connected_components(coo_matrix((np.ones(k.sum()),(e[k,0],e[k,1])),shape=(n,n)),directed=False)[1]; return l,np.bincount(l,minlength=n)
def reach(l,m,n): return (np.bincount(l,m.astype(float),n)>0)[l]
def classify(xy, lay, w, border, I, B, small=20):
    """enclosed: non-wall profile whose cluster inside its own section misses the border. open3: enclosed there, but its stack cluster reaches the
    lateral border with >= small profiles. ends: the stack cluster touches the first or last section, so 'sealed' cannot be concluded."""
    n=len(w); nw=~w; l2,_=comp(I,w,n); enc=nw&~reach(l2,border&nw,n); l3,s3=comp(np.r_[I,B],w,n); op=reach(l3,border&nw,n)&(s3[l3]>=small); ends=reach(l3,nw&((lay==lay.min())|(lay==lay.max())),n)
    return enc,enc&op,enc&~op&~ends&~reach(l3,border&nw,n),l2,l3
