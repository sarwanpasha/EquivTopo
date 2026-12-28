# Figure: most persistent H1 classes of LTopo's learned filtration, drawn as the hole regions they enclose on H&E.
# Hole of a class killed by triangle t at d: triangles still absent just before d (filtration >= d), connected to t via still-absent edges.
# Usage: ./py cycles_fig.py <dataset> <variant> <seed> [n_examples] [top_k]
import sys, os, json, numpy as np, torch
import train as T
from ltopo import LTopoNet
from torch_geometric.loader import DataLoader
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

W = T.W
CT = ["neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective", "mitosis"]
ds, var, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
nex = int(sys.argv[4]) if len(sys.argv) > 4 else 4
K = int(sys.argv[5]) if len(sys.argv) > 5 else 5
tag = f"{ds}_graph_{var}_s{seed}_lr0.001"
ck = torch.load(f"{W}/models/{tag}.pt", weights_only=False)
cache = torch.load(f"{W}/cache/{ds}.pt", weights_only=False)
meta, graphs = cache["meta"], cache["graphs"]
split = json.load(open(f"{W}/splits/{ds}.json"))[str(seed)]
T.LT = True
mode = {"ltopo": "learn", "ltopo_type": "type", "ltopo_geo": "geo"}[var]
model = LTopoNet(ck["in_dim"], ck["n_out"], level="graph", mode=mode, n_ct=meta["n_ct"], dmax=meta.get("dmax", 40.0))
model.load_state_dict(ck["state"]); model.eval()
classes = meta.get("graph_classes") or [str(c) for c in range(ck["n_out"])]


def hole(tris, edges, fv, t_idx, d):
    tv = fv[tris].max(1)
    ekey = lambda a, b: (min(a, b), max(a, b))
    ev = {ekey(*e): max(fv[e[0]], fv[e[1]]) for e in edges}
    by_edge = {}
    for i, tr in enumerate(tris):
        for a, b in ((tr[0], tr[1]), (tr[1], tr[2]), (tr[0], tr[2])):
            by_edge.setdefault(ekey(a, b), []).append(i)
    seen, stack, eps = {t_idx}, [t_idx], 1e-9
    while stack:
        i = stack.pop(); tr = tris[i]
        for a, b in ((tr[0], tr[1]), (tr[1], tr[2]), (tr[0], tr[2])):
            k = ekey(a, b)
            if ev.get(k, np.inf) < d - eps:
                continue
            for j in by_edge.get(k, []):
                if j not in seen and tv[j] >= d - eps:
                    seen.add(j); stack.append(j)
    return sorted(seen)


rows = []
for i in split["test"]:
    g = graphs[i]
    if g["y"] < 0:
        continue
    d_ = T.to_data(g, "graph", False, meta["n_ct"])
    b_ = next(iter(DataLoader([d_], batch_size=1, follow_batch=["pd0", "pd1"])))
    with torch.no_grad():
        e = model.explain(b_)
    pred = int(e["out"].argmax(-1)[0])
    if pred != g["y"]:
        continue
    P = e["pairs"][1]
    if len(P["b"]) == 0:
        continue
    pers = (P["d"] - P["b"]).numpy(); fin = ~(P["ds"] < 0).all(1).numpy()
    order = [j for j in np.argsort(-pers) if fin[j]][:K]
    tris = np.asarray(d_.dl_tris); edges = np.asarray(d_.dl_edges)
    tris = tris.T if tris.ndim == 2 and tris.shape[0] == 3 and tris.shape[1] != 3 else tris.reshape(-1, 3)
    edges = edges.T if edges.ndim == 2 and edges.shape[0] == 2 and edges.shape[1] != 2 else edges.reshape(-1, 2)
    F = e["F"].detach().numpy().reshape(len(g["pos"]), -1)
    holes = []
    for j in order:
        c = int(P["ch"][j]); dv = float(P["d"][j]); fv = F[:, c]
        dsx = sorted(int(v) for v in P["ds"][j].tolist() if v >= 0)
        cand = [t for t in range(len(tris)) if sorted(tris[t].tolist()) == dsx]
        if not cand:
            continue
        holes.append((hole(tris, edges, fv, cand[0], dv), float(pers[j]), c))
    rows.append(dict(name=g["name"], y=g["y"], pos=np.asarray(g["pos"], float), ct=np.asarray(g["ct"]).astype(int), tris=tris, holes=holes,
                     score=sum(h[1] for h in holes)))

pick = []
for c in sorted(set(r["y"] for r in rows)):
    pick += sorted([r for r in rows if r["y"] == c], key=lambda r: -r["score"])[:max(1, nex // 2)]
pick = pick[:nex]
fig, ax = plt.subplots(1, len(pick), figsize=(4.6 * len(pick), 4.8), squeeze=False)
root = f"{W}/datasets/{ds.rstrip('2')}/png05"
cmap = plt.get_cmap("tab10"); hcol = plt.get_cmap("autumn")
for k, r in enumerate(pick):
    a = ax[0, k]; f = f"{root}/{r['name']}.png"
    im = plt.imread(f) if os.path.exists(f) else None
    p = r["pos"]
    if im is not None:
        if p[:, 0].max() < 0.6 * im.shape[1] and p[:, 1].max() < 0.6 * im.shape[0]:
            p = p * 2.0
        a.imshow(im, alpha=0.6)
    for t in np.unique(r["ct"]):
        m = r["ct"] == t
        a.scatter(p[m, 0], p[m, 1], s=2, color=cmap(t), label=CT[t])
    for h, (tri_ids, pr, c) in enumerate(r["holes"]):
        polys = [p[r["tris"][t]] for t in tri_ids]
        a.add_collection(PolyCollection(polys, facecolor=hcol(h / max(1, len(r["holes"]))), edgecolor="none", alpha=0.45))
    a.set_title(f"{classes[r['y']]}: top-{len(r['holes'])} persistent H1 holes", fontsize=9)
    a.set_xticks([]); a.set_yticks([])
ax[0, 0].legend(markerscale=4, fontsize=6, loc="lower left")
plt.tight_layout()
out = f"{W}/interp/{tag}_cycles.png"
plt.savefig(out, dpi=170); print("figure", out, "examples", len(pick))
