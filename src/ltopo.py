"""LTopo: learnable, cell-type-aware lower-star persistence on the Delaunay complex of nuclei.

For each graph, the cell complex K is the Delaunay triangulation of the centroids restricted to
simplices whose edges are all shorter than RMAX um (an alpha-like cut that leaves lumens and
large gaps open). A network predicts C filtration functions f_c: V -> (0,1) from invariant node
embeddings; each simplex receives max over its vertices (lower-star filtration). Persistence
pairs (H0, H1) are computed with GUDHI; birth/death values are gathered from f with autograd,
so gradients reach the filtration network. Essential classes die at 1.

Outputs: per-graph PersLay vectors (one DeepSet per homology dimension, channel one-hot appended)
and per-node attributions (each pair's embedding is added to its birth and death vertex), which
localise topological evidence on individual cells for interpretability.
"""
import numpy as np, torch, torch.nn as nn, gudhi
from torch_geometric.utils import scatter

RMAX = 40.0


def delaunay_complex(pos, rmax=RMAX):
    """pos: [n,2] numpy (um). Returns edges [E,2], tris [T,3] (local indices)."""
    from scipy.spatial import Delaunay
    n = len(pos)
    if n < 3:
        e = np.array([[0, 1]]) if n == 2 else np.zeros((0, 2), int)
        return e.astype(np.int64), np.zeros((0, 3), np.int64)
    try:
        tri = Delaunay(pos).simplices
    except Exception:
        return np.zeros((0, 2), np.int64), np.zeros((0, 3), np.int64)
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [0, 2]]])
    e = np.unique(np.sort(e, 1), axis=0)
    L = np.linalg.norm(pos[e[:, 0]] - pos[e[:, 1]], axis=1)
    ok = set(map(tuple, e[L <= rmax]))
    e = e[L <= rmax]
    st = np.sort(tri, 1)
    keep = np.array([(a, b) in ok and (b, c) in ok and (a, c) in ok for a, b, c in st], bool) if len(st) else np.zeros(0, bool)
    return e.astype(np.int64), st[keep].astype(np.int64)


def lowerstar_pairs(f, edges, tris):
    """f: [n] numpy. Returns {0: (bs, ds), 1: (bs, ds)}: birth/death simplices as vertex rows padded with -1
    ([M,3]); ds row is all -1 for essential classes. Zero-persistence pairs are dropped."""
    n = len(f); st = gudhi.SimplexTree()
    st.insert_batch(np.arange(n)[None, :], f.astype(np.float64))
    if len(edges):
        st.insert_batch(edges.T, np.maximum(f[edges[:, 0]], f[edges[:, 1]]).astype(np.float64))
    if len(tris):
        st.insert_batch(tris.T, f[tris].max(1).astype(np.float64))
    st.compute_persistence(persistence_dim_max=True)
    out = {0: ([], []), 1: ([], [])}
    for b, d in st.persistence_pairs():
        k = len(b) - 1
        if k > 1:
            continue
        if len(d) and f[d].max() - f[b].max() <= 1e-7:
            continue
        out[k][0].append(list(b) + [-1] * (3 - len(b)))
        out[k][1].append(list(d) + [-1] * (3 - len(d)) if len(d) else [-1, -1, -1])
    return {k: (np.array(v[0], np.int64).reshape(-1, 3), np.array(v[1], np.int64).reshape(-1, 3)) for k, v in out.items()}


def _smax(F, S, ch, tau):
    """Simplex value = max of vertex values (exact lower-star value) and a continuous soft-argmax
    credit over the simplex vertices (for per-node attribution)."""
    m = S >= 0
    V = F[S.clamp(min=0), ch[:, None].expand_as(S)]
    V = V.masked_fill(~m, -1e9)
    val = V.max(1).values
    w = torch.softmax(V / tau, 1) * m
    return val, w


def batch_persistence(F, ptr, edges_l, tris_l, tau=0.01):
    """F: [N,C] tensor. Returns per dim: dict(b, d [M]; ch, g [M]; bs, ds [M,3] global vertex ids;
    wb, wd [M,3] continuous vertex credits)."""
    Fn = F.detach().cpu().numpy(); C = F.shape[1]
    acc = {k: {"bs": [], "ds": [], "ch": [], "g": []} for k in (0, 1)}
    for gi in range(len(ptr) - 1):
        s, t = int(ptr[gi]), int(ptr[gi + 1])
        for c in range(C):
            pr = lowerstar_pairs(Fn[s:t, c], edges_l[gi], tris_l[gi])
            for k in (0, 1):
                bs, ds = pr[k]
                if len(bs) == 0:
                    continue
                acc[k]["bs"].append(np.where(bs >= 0, bs + s, -1)); acc[k]["ds"].append(np.where(ds >= 0, ds + s, -1))
                acc[k]["ch"].append(np.full(len(bs), c)); acc[k]["g"].append(np.full(len(bs), gi))
    res = {}; dev = F.device
    for k in (0, 1):
        if acc[k]["bs"]:
            bs = torch.as_tensor(np.concatenate(acc[k]["bs"]), device=dev); ds = torch.as_tensor(np.concatenate(acc[k]["ds"]), device=dev)
            ch = torch.as_tensor(np.concatenate(acc[k]["ch"]), device=dev); g = torch.as_tensor(np.concatenate(acc[k]["g"]), device=dev)
            b, wb = _smax(F, bs, ch, tau)
            ess = (ds < 0).all(1)
            d, wd = _smax(F, ds.masked_fill(ess[:, None], 0).where(~ess[:, None], ds), ch, tau) if True else (None, None)
            d = torch.where(ess, torch.ones_like(b), d); wd = wd * (~ess)[:, None]
        else:
            z = torch.zeros(0, dtype=torch.long, device=dev); bs = ds = z.new_zeros(0, 3); ch = g = z
            b = d = F.new_zeros(0); wb = wd = F.new_zeros(0, 3)
        res[k] = dict(b=b, d=d, ch=ch, g=g, bs=bs, ds=ds, wb=wb, wd=wd)
    return res


class PairSet(nn.Module):
    """PersLay-style DeepSet over (b, d, d-b, onehot(channel)); returns graph vectors and per-node attributions."""

    def __init__(self, C, h):
        super().__init__()
        self.C = C
        self.phi = nn.Sequential(nn.Linear(3 + C, h), nn.ReLU(), nn.Linear(h, h))
        self.w = nn.Sequential(nn.Linear(3 + C, h), nn.ReLU(), nn.Linear(h, 1), nn.Sigmoid())
        self.rho = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        self.h = h
        self.tau = 0.02

    def forward(self, P, G, N):
        if P["b"].numel() == 0:
            z = P["b"].new_zeros(G, self.h)
            return self.rho(z), P["b"].new_zeros(N, self.h)
        x = torch.cat([P["b"][:, None], P["d"][:, None], (P["d"] - P["b"])[:, None],
                       nn.functional.one_hot(P["ch"], self.C).float()], -1)
        # persistence gate: diagonal points contribute exactly 0, so the readout is continuous in f
        gate = torch.tanh((P["d"] - P["b"]).clamp(min=0) / self.tau)[:, None]
        e = gate * self.w(x) * self.phi(x)
        z = scatter(e, P["g"], dim=0, dim_size=G, reduce="sum")
        node = P["b"].new_zeros(N, e.size(1))
        for S, Wt in ((P["bs"], P["wb"]), (P["ds"], P["wd"])):
            m = (S >= 0) & (Wt > 0)
            if m.any():
                rows, cols = m.nonzero(as_tuple=True)
                node = node.index_add(0, S[rows, cols], Wt[rows, cols, None] * e[rows])
        return self.rho(z), node


class LTopoNet(nn.Module):
    """Invariant MPNN backbone + learnable type-aware filtration + persistence readout.
    mode: 'learn' (f from node embeddings), 'type' (fixed per-type indicator filtrations), 'geo' (f from geometry only)."""

    def __init__(self, in_dim, n_out, level="graph", mode="learn", C=4, n_ct=0, h=64, L=2, B=16, dmax=40.0):
        super().__init__()
        from model import GaussianBasis, InvariantMPLayer, mlp
        self.level, self.mode, self.h = level, mode, h
        self.embed = nn.Linear(in_dim, h); self.rbf = GaussianBasis(B, dmax)
        self.layers = nn.ModuleList([InvariantMPLayer(h, B) for _ in range(L)])
        if mode == "type":
            C = max(1, n_ct); self.n_ct = n_ct
        elif mode == "geo":
            self.fnet = nn.Sequential(nn.Linear(20, h), nn.ReLU(), nn.Linear(h, C))
        else:
            self.fnet = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, C))
        self.C = C
        self.ps0, self.ps1 = PairSet(C, h), PairSet(C, h)
        head_in = h + 2 * h + (C if level == "node" else 0)
        self.head = mlp(head_in, h, n_out)

    def filtration(self, data, hN):
        if self.mode == "type":
            ct = data.ct.clamp(min=0)
            # channel c: cells of type c enter at 0.25, others at 0.75 (+ tiny geometric tie-break)
            F = torch.full((hN.size(0), self.C), 0.75, device=hN.device)
            F[torch.arange(hN.size(0), device=hN.device), ct.clamp(max=self.C - 1)] = 0.25
            return F + 1e-3 * data.geo[:, :1] / 80.0
        if self.mode == "geo":
            return torch.sigmoid(self.fnet(data.geo / 40.0))
        return torch.sigmoid(self.fnet(hN))

    def forward(self, data):
        G = int(data.batch.max()) + 1; N = data.pos.size(0)
        h = self.embed(data.x)
        src, dst = data.edge_index
        eb = self.rbf((data.pos[src] - data.pos[dst]).norm(dim=-1))
        for layer in self.layers:
            h = layer(h, eb, data.edge_index)
        g = scatter(h, data.batch, dim=0, dim_size=G, reduce="mean")
        F = self.filtration(data, h)
        P = batch_persistence(F, data.ptr.tolist(), data.dl_edges, data.dl_tris)
        z0, n0 = self.ps0(P[0], G, N); z1, n1 = self.ps1(P[1], G, N)
        self._last = dict(F=F.detach(), P={k: {a: v.detach() for a, v in P[k].items()} for k in P}, n0=n0.detach(), n1=n1.detach())
        if self.level == "graph":
            return self.head(torch.cat([g, z0, z1], -1))
        # per-cell head: own embedding + patch-level topological context + own filtration values
        # (all continuous in the input, hence exactly E(2)-invariant); pair->cell attributions are kept
        # out of the predictor and exposed through explain() for interpretability.
        return self.head(torch.cat([h, z0[data.batch], z1[data.batch], F], -1))

    @torch.no_grad()
    def explain(self, data):
        """Run forward and return filtration values, persistence pairs (with birth/death simplices) and
        per-cell attribution norms for H0 and H1."""
        out = self.forward(data); s = self._last
        return dict(out=out, F=s["F"], pairs=s["P"], attr_h0=s["n0"].norm(dim=-1), attr_h1=s["n1"].norm(dim=-1))
