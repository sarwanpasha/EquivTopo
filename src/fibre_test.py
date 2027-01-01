"""Exact test for enclosure beyond pairwise organisation (Besag & Clifford 1989 parallel test on the contact fibre).
Under ANY model whose likelihood depends on the labels only through type counts and type-by-type contact counts (all Potts-type pairwise
models on the graph), the labels are uniform given those counts. Swapping the labels of two non-adjacent cells with identical
neighbour-type histograms preserves the counts exactly and is reversible for the uniform law. Running the chain from the observed graph to
a hidden state and then M independent chains from it makes observed and sampled statistics exchangeable, without any mixing assumption."""
import os, sys, ctypes as ct, subprocess, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); from enclosure import complex_, raw
so = os.path.join(H, 'fibre.so')
def lib():
    if not os.path.exists(so): subprocess.check_call(['gcc', '-O3', '-shared', '-fPIC', '-o', so, os.path.join(H, 'fibre.c'), '-lm'])
    L = ct.CDLL(so); I = np.ctypeslib.ndpointer(np.int32, flags='C'); L.fibre.argtypes = [ct.c_int, ct.c_int, I, I, I, ct.c_long, ct.c_uint64]; L.fibre.restype = ct.c_long; return L


def fibre_z(pos, cls, K, walls, M=99, sweeps=400, seed=0, rmax=40.):
    """pooled z of enclosure counts against the contact fibre (Zf) and against random shuffles (Zs); mean zero exactly under each null"""
    L = lib(); cx = complex_(pos, rmax); e, n = cx[1], len(cls); a = np.r_[e[:, 0], e[:, 1]]; b = np.r_[e[:, 1], e[:, 0]]; o = np.argsort(a, kind='stable')
    p = np.r_[0, np.cumsum(np.bincount(a, minlength=n))].astype(np.int32); nb = b[o].astype(np.int32); cls = np.ascontiguousarray(cls, np.int32)
    E0, C0 = raw(cls, K, cx, walls); st = sweeps * n; h = cls.copy(); L.fibre(n, K, p, nb, h, st, seed * 1009 + 1); F, S = [], []; r = np.random.default_rng(seed); ch = 0
    for m in range(M):
        c = h.copy(); L.fibre(n, K, p, nb, c, st, seed * 1009 + 2 + m); E, C = raw(c, K, cx, walls)
        if (C != C0).any(): raise RuntimeError('contacts not preserved')
        F.append(E); ch += (c != cls).mean() / M; S.append(raw(r.permutation(cls), K, cx, walls)[0])
    def z(P): q = np.concatenate([E0[None], np.stack(P)]); return (E0 - q.mean(0)) / np.sqrt(q.var(0) + 1.0)
    return dict(E=E0, mF=np.mean(F, 0), mS=np.mean(S, 0), Zf=z(F), Zs=z(S), changed=ch)
