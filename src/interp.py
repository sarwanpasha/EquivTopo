# LTopo interpretability: per-nucleus topological attribution from LTopoNet.explain() on held-out graphs.
# Usage: ./py interp.py <dataset> <variant> <seed> [n_fig]
# Needs a model saved by train.py with SAVE_MODEL=1 (W/models/<tag>.pt).
import sys, os, json, numpy as np, torch
import train as T
from ltopo import LTopoNet
from torch_geometric.loader import DataLoader

W = T.W
CT = ["neutrophil", "epithelial", "lymphocyte", "plasma", "eosinophil", "connective", "mitosis"]
ds, var, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
nfig = int(sys.argv[4]) if len(sys.argv) > 4 else 4
tag = f"{ds}_graph_{var}_s{seed}_lr0.001"
ck = torch.load(f"{W}/models/{tag}.pt", weights_only=False)
cache = torch.load(f"{W}/cache/{ds}.pt", weights_only=False)
meta, graphs = cache["meta"], cache["graphs"]
split = json.load(open(f"{W}/splits/{ds}.json"))[str(seed)]
T.LT = True  # to_data builds the Delaunay complex only when LT is set
mode = {"ltopo": "learn", "ltopo_type": "type", "ltopo_geo": "geo"}[var]
model = LTopoNet(ck["in_dim"], ck["n_out"], level="graph", mode=mode, n_ct=meta["n_ct"], dmax=meta.get("dmax", 40.0))
model.load_state_dict(ck["state"]); model.eval()
classes = meta.get("graph_classes") or [str(c) for c in range(ck["n_out"])]

recs = []
for i in split["test"]:
    g = graphs[i]
    if g["y"] < 0:
        continue
    d = T.to_data(g, "graph", False, meta["n_ct"])
    b = next(iter(DataLoader([d], batch_size=1, follow_batch=["pd0", "pd1"])))
    with torch.no_grad():
        e = model.explain(b)
    a = (e["attr_h0"] + e["attr_h1"]).numpy()
    recs.append(dict(name=g["name"], y=int(g["y"]), pred=int(e["out"].argmax(-1)[0]), pos=np.asarray(g["pos"]),
                     ct=np.asarray(g["ct"]).astype(int), a0=e["attr_h0"].numpy(), a1=e["attr_h1"].numpy(), a=a,
                     F=e["F"].detach().numpy().reshape(len(a), -1)))
os.makedirs(f"{W}/interp", exist_ok=True)
np.savez_compressed(f"{W}/interp/{tag}.npz", recs=np.array(recs, dtype=object), classes=np.array(classes))
acc = np.mean([r["y"] == r["pred"] for r in recs])
print(tag, "test graphs", len(recs), "acc", round(float(acc), 3))

# Enrichment: share of a graph's attribution carried by each cell type / that type's share of nuclei (>1 = over-used).
lines = ["class,cell_type,count_share,attr_share,attr_share_H1,enrichment,enrichment_H1,n_graphs"]
for c in sorted(set(r["y"] for r in recs)):
    R = [r for r in recs if r["y"] == c]
    for k, nm in enumerate(CT):
        cs = [np.mean(r["ct"] == k) for r in R]
        As = [r["a"][r["ct"] == k].sum() / max(r["a"].sum(), 1e-12) for r in R]
        A1 = [r["a1"][r["ct"] == k].sum() / max(r["a1"].sum(), 1e-12) for r in R]
        cm, am, a1m = np.mean(cs), np.mean(As), np.mean(A1)
        if cm < 1e-4:
            continue
        lines.append(f"{classes[c]},{nm},{cm:.4f},{am:.4f},{a1m:.4f},{am / cm:.3f},{a1m / cm:.3f},{len(R)}")
open(f"{W}/interp/{tag}_enrichment.csv", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
ok = [r for r in recs if r["y"] == r["pred"]]
pick = []
for c in sorted(set(r["y"] for r in ok)):
    pick += sorted([r for r in ok if r["y"] == c], key=lambda r: -r["a"].max())[:max(1, nfig // 2)]
pick = pick[:nfig]
if pick:
    cols = plt.get_cmap("tab10")
    fig, ax = plt.subplots(len(pick), 2, figsize=(9, 4.4 * len(pick)), squeeze=False)
    root = f"{W}/datasets/{ds.rstrip('2')}/png05"
    for j, r in enumerate(pick):
        _f = f"{root}/{r['name']}.png"; im = (plt.imread(_f)[..., :3][..., ::-1] if os.path.exists(_f) else None)
        for k in range(2):
            if im is not None:
                ax[j, k].imshow(im[..., ::-1], alpha=0.55)
            ax[j, k].set_xticks([]); ax[j, k].set_yticks([])
        p = r["pos"].astype(float)
        if im is not None and p[:, 0].max() < 0.6 * im.shape[1] and p[:, 1].max() < 0.6 * im.shape[0]:
            p = p * 2.0  # positions stored in um; png05 images are 0.5 um/px
        for t in np.unique(r["ct"]):
            m = r["ct"] == t
            ax[j, 0].scatter(p[m, 0], p[m, 1], s=3, color=cols(t), label=CT[t])
        ax[j, 0].legend(markerscale=4, fontsize=6, loc="lower right")
        ax[j, 0].set_title(f"{r['name']}  (class {classes[r['y']]})", fontsize=8)
        sc = ax[j, 1].scatter(p[:, 0], p[:, 1], s=3, c=r["a"], cmap="magma", vmax=np.quantile(r["a"], 0.99) + 1e-12)
        ax[j, 1].set_title("LTopo attribution (H0+H1)", fontsize=8)
        plt.colorbar(sc, ax=ax[j, 1], fraction=0.035)
    plt.tight_layout(); plt.savefig(f"{W}/interp/{tag}_fig.png", dpi=150)
    print("figure", f"{W}/interp/{tag}_fig.png")
