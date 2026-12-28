"""EquivTopo models.

All encoders consume a PyG batch with fields:
  x        [N, F]   node input features (one-hot cell type, or constant ones when hidden)
  pos      [N, 2]   nucleus centroids in micrometres
  edge_index        symmetric kNN graph
  batch    [N]      graph index
  pd0,pd1  [M, 2]   persistence pairs (birth, death) in micrometres, with pd0_batch/pd1_batch
  dh       [G, 32]  pairwise-distance histogram (control)
  geo      [N, 20]  per-node coordinate-free geometry: 16 sorted kNN distances + 4 radius counts (control)
  stats    [G, 3]   log #cells, density, mean 1-NN distance (control)

Variants (string flags):
  equiv        distance-only invariant MPNN (backbone)
  topo         + PersLay(H0) + PersLay(H1)
  topo_h0      + PersLay(H0) only, second slot filled by a zero-input DeepSet of same size (capacity kept)
  topo_h1      + PersLay(H1) only, likewise
  topo_shuf    + PersLay on diagrams permuted across graphs (shuffled-diagram control; permutation fixed at load)
  cap          + two DeepSets over final node embeddings (capacity-matched, no new information)
  geo          + two DeepSets over per-node kNN-distance/density descriptors (strong coordinate-free geometry)
  dh           + MLP on 32-bin distance histogram (old control), padded to same output size
  gat          GAT with raw positions as node features (non-invariant baseline)
Any variant may add "+stats" to concatenate cell-count/density scalars before the head.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.utils import scatter


def mlp(i, h, o, act_last=False):
    layers = [nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o)]
    if act_last:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class GaussianBasis(nn.Module):
    def __init__(self, B=16, dmax=40.0):
        super().__init__()
        self.register_buffer("mu", torch.linspace(0, dmax, B))
        self.sigma = 1.5 * dmax / B

    def forward(self, d):
        return torch.exp(-((d[:, None] - self.mu[None, :]) ** 2) / (2 * self.sigma ** 2))


class InvariantMPLayer(nn.Module):
    def __init__(self, h, B):
        super().__init__()
        self.msg = mlp(h + B, h, h)
        self.upd = mlp(2 * h, h, h)

    def forward(self, h, eb, edge_index):
        src, dst = edge_index
        m = self.msg(torch.cat([h[src], eb], -1))
        m = scatter(m, dst, dim=0, dim_size=h.size(0), reduce="mean")
        return self.upd(torch.cat([h, m], -1))


class DeepSet(nn.Module):
    """rho( sum_x w(x) phi(x) ) per set; PersLay form when inputs are (b,d)/s."""

    def __init__(self, in_dim, h, out):
        super().__init__()
        self.phi = mlp(in_dim, h, h)
        self.w = nn.Sequential(mlp(in_dim, h, 1), nn.Sigmoid())
        self.rho = mlp(h, h, out)
        self.h = h

    def forward(self, x, idx, G):
        if x.numel() == 0:
            z = x.new_zeros(G, self.h)
        else:
            z = scatter(self.w(x) * self.phi(x), idx, dim=0, dim_size=G, reduce="sum")
        return self.rho(z)


class EquivTopoNet(nn.Module):
    def __init__(self, in_dim, n_out, variant="equiv", level="graph", h=64, L=2, B=16, dmax=40.0, use_stats=False):
        super().__init__()
        self.variant, self.level, self.h, self.use_stats, self.dmax = variant, level, h, use_stats, dmax
        self.embed = nn.Linear(in_dim, h)
        self.rbf = GaussianBasis(B, dmax)
        self.layers = nn.ModuleList([InvariantMPLayer(h, B) for _ in range(L)])
        extra = 0
        if variant in ("topo", "topo_h0", "topo_h1", "topo_shuf"):
            self.ds0, self.ds1 = DeepSet(2, h, h), DeepSet(2, h, h); extra = 2 * h
        elif variant == "cap":
            self.ds0, self.ds1 = DeepSet(h, h, h), DeepSet(h, h, h); extra = 2 * h
        elif variant == "geo":
            self.ds0, self.ds1 = DeepSet(20, h, h), DeepSet(20, h, h); extra = 2 * h
        elif variant == "dh":
            self.dhm = mlp(32, h, 2 * h); extra = 2 * h
        elif variant != "equiv":
            raise ValueError(variant)
        self.extra = extra
        head_in = h + extra + (3 if use_stats else 0)
        self.head = mlp(head_in, h, n_out)

    def encode(self, data):
        G = int(data.batch.max()) + 1 if data.batch is not None else 1
        h = self.embed(data.x)
        src, dst = data.edge_index
        d = (data.pos[src] - data.pos[dst]).norm(dim=-1)
        eb = self.rbf(d)
        for layer in self.layers:
            h = layer(h, eb, data.edge_index)
        g = scatter(h, data.batch, dim=0, dim_size=G, reduce="mean")
        parts = []
        v, s = self.variant, self.dmax
        if v in ("topo", "topo_shuf"):
            parts += [self.ds0(data.pd0 / s, data.pd0_batch, G), self.ds1(data.pd1 / s, data.pd1_batch, G)]
        elif v == "topo_h0":
            parts += [self.ds0(data.pd0 / s, data.pd0_batch, G), self.ds1(data.pd1[:0] / s, data.pd1_batch[:0], G)]
        elif v == "topo_h1":
            parts += [self.ds0(data.pd0[:0] / s, data.pd0_batch[:0], G), self.ds1(data.pd1 / s, data.pd1_batch, G)]
        elif v == "cap":
            parts += [self.ds0(h, data.batch, G), self.ds1(h, data.batch, G)]
        elif v == "geo":
            gf = data.geo / s
            parts += [self.ds0(gf, data.batch, G), self.ds1(gf, data.batch, G)]
        elif v == "dh":
            parts += [self.dhm(data.dh)]
        return h, g, parts, G

    def forward(self, data):
        h, g, parts, G = self.encode(data)
        stats = [data.stats] if self.use_stats else []
        if self.level == "graph":
            return self.head(torch.cat([g] + parts + stats, -1))
        # node level: broadcast graph-level context to each node
        ctx = torch.cat(parts + stats, -1) if (parts or stats) else None
        z = h if ctx is None else torch.cat([h, ctx[data.batch]], -1)
        # head input expects h + extra (+3); node-level h replaces g
        return self.head(z)


class GATBaseline(nn.Module):
    """Positions as raw node features: not E(2)-invariant."""

    def __init__(self, in_dim, n_out, level="graph", h=64, heads=4, use_stats=False):
        super().__init__()
        self.level, self.use_stats = level, use_stats
        self.c1 = GATConv(in_dim + 2, h, heads=heads, concat=False)
        self.c2 = GATConv(h, h, heads=heads, concat=False)
        self.head = mlp(h + (3 if use_stats else 0), h, n_out)

    def forward(self, data):
        G = int(data.batch.max()) + 1
        x = torch.cat([data.x, data.pos / 100.0], -1)
        h = F.elu(self.c1(x, data.edge_index))
        h = F.elu(self.c2(h, data.edge_index))
        if self.level == "graph":
            z = scatter(h, data.batch, dim=0, dim_size=G, reduce="mean")
            if self.use_stats:
                z = torch.cat([z, data.stats], -1)
            return self.head(z)
        if self.use_stats:
            h = torch.cat([h, data.stats[data.batch]], -1)
        return self.head(h)


def build_model(variant, in_dim, n_out, level, dmax=40.0):
    use_stats = variant.endswith("+stats")
    base = variant.replace("+stats", "")
    if base == "gat":
        return GATBaseline(in_dim, n_out, level=level, use_stats=use_stats)
    return EquivTopoNet(in_dim, n_out, variant=base, level=level, dmax=dmax, use_stats=use_stats)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
