"""Synthetic separation benchmark 'synring' (graph task, 2 classes).

Each patch (128 um) has a tumour nest (type 0) of radius r, an immune ring (type 1) at radius r+8 um,
and stroma (type 2) filling the rest, all on a jittered hexagonal lattice (spacing ~8 um), so point
positions follow the same distribution in both classes. Class 0: the immune ring is closed.
Class 1: immune cells on a 90-degree arc swap types with an equal number of randomly chosen stroma
cells, so cell-type counts are identical and positions are identical; only the type arrangement
(closed vs open immune loop) differs. Untyped geometry and distance statistics carry no label signal
by construction; type-aware H1 does.
"""
import os, sys, json, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build
W = build.W


SIZE = 128.0


def patch(seed):
    """Patch of side SIZE um. Ring radius scales with SIZE; the gap is a fixed 40 um arc, so the fraction
    of cells near the gap shrinks as SIZE grows (Theorem 1(b) regime)."""
    rng = np.random.RandomState(seed)
    lab = seed % 2
    s = 8.0; S = SIZE
    xs, ys = np.meshgrid(np.arange(0, S, s), np.arange(0, S, s * np.sqrt(3) / 2))
    xs = xs + (np.arange(xs.shape[0])[:, None] % 2) * s / 2
    pos = np.stack([xs.ravel(), ys.ravel()], 1) + rng.randn(xs.size, 2) * 1.2
    c = np.array([S / 2, S / 2]) + rng.randn(2) * S / 20
    r = rng.uniform(0.17, 0.25) * S
    rad = np.linalg.norm(pos - c, axis=1)
    ct = np.full(len(pos), 2)
    ct[rad < r] = 0
    ring = (rad >= r) & (rad < r + s * 1.1)
    ct[ring] = 1
    if lab == 1:
        ang = np.arctan2(pos[:, 1] - c[1], pos[:, 0] - c[0]); a0 = rng.uniform(-np.pi, np.pi)
        dang = np.angle(np.exp(1j * (ang - a0)))
        gap = ring & (np.abs(dang) * (r + s / 2) < 20.0)
        stroma = np.where((ct == 2) & (rad > r + 4 * s))[0]
        swap = rng.choice(stroma, gap.sum(), replace=False)
        ct[gap] = 2; ct[swap] = 1
    th = rng.uniform(0, 2 * np.pi); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    pos = (pos - S / 2) @ R.T + S / 2
    return (pos, ct, ct, lab, f"g{seed // 4}", dict(idx=seed))


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    SIZE = float(sys.argv[2]) if len(sys.argv) > 2 else 128.0
    name = "synring" if SIZE == 128.0 else f"synring{int(SIZE)}"
    globals()["SIZE"] = SIZE
    with Pool(64) as p:
        items = p.map(patch, range(n))
        graphs = [g for g in p.imap(build.finish, items, chunksize=8) if g is not None]
    meta = dict(name=name, n_ct=3, n_node_cls=3, n_graph_cls=2, dmax=40.0, mpp=1.0,
                graph_classes=["closed_ring", "open_ring"], node_classes=["tumour", "immune", "stroma"])
    torch.save({"meta": meta, "graphs": graphs}, W + f"/cache/{name}.pt")
    json.dump(build.make_splits(graphs, "synring"), open(W + f"/splits/{name}.json", "w"))
    y = np.array([g["y"] for g in graphs]); ct = np.array([np.bincount(g["ct"], minlength=3) for g in graphs])
    print(name, len(graphs), "labels", np.bincount(y).tolist(), "type counts mean by class",
          ct[y == 0].mean(0).round(1).tolist(), ct[y == 1].mean(0).round(1).tolist())
