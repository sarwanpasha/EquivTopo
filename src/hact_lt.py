"""HACT-Net + topology branches on the same patches, splits and checkpoint rule as hact.py / train.py.

Variants:
  hact_lt    HACT-Net + LTopo: learned filtration (C=4) from HACT cell embeddings, lower-star persistence
             on the Delaunay complex of nuclei (r_max 40 um), PersLay readout (continuous gate)
  hact_cap   HACT-Net + two DeepSets over the same cell embeddings (capacity-matched, no topology)
  hact_topo  HACT-Net + PersLay on untyped Vietoris-Rips diagrams of the centroids
The plain 'hact' baseline comes from hact.py (identical protocol).
"""
import os, json, argparse, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
from hact import GIN
from ltopo import delaunay_complex, batch_persistence, PairSet
from model import DeepSet
W = "/path/to/EquivTopo_work"


class HD(Data):
    def __inc__(self, key, value, *args, **kw):
        if key in ("te", "assign_global"): return self.tf.size(0)
        return super().__inc__(key, value, *args, **kw)

    def __cat_dim__(self, key, value, *args, **kw):
        if key in ("te", "edge_index"): return -1
        return super().__cat_dim__(key, value, *args, **kw)


class HACTPlus(nn.Module):
    def __init__(self, cin, tin, n_out, variant, h=64, C=4):
        super().__init__()
        self.variant = variant
        self.cg = GIN(cin, h); self.tg = GIN(tin + 3 * h, h)
        if variant == "hact_lt":
            self.fnet = nn.Sequential(nn.Linear(3 * h, h), nn.ReLU(), nn.Linear(h, C))
            self.ps0, self.ps1 = PairSet(C, h), PairSet(C, h)
        elif variant == "hact_cap":
            self.ds0, self.ds1 = DeepSet(3 * h, h, h), DeepSet(3 * h, h, h)
        elif variant == "hact_topo":
            self.ds0, self.ds1 = DeepSet(2, h, h), DeepSet(2, h, h)
        self.head = nn.Sequential(nn.Linear(3 * h + 2 * h, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, n_out))

    def forward(self, b):
        G = int(b.y.size(0)); N = b.x.size(0)
        hc = self.cg(b.x, b.edge_index)
        pooled = scatter(hc, b.assign_global, dim=0, dim_size=b.tf.size(0), reduce="sum")
        ht = self.tg(torch.cat([b.tf, pooled], -1), b.te)
        r = scatter(ht, b.tf_batch, dim=0, dim_size=G, reduce="mean")
        if self.variant == "hact_lt":
            Fv = torch.sigmoid(self.fnet(hc))
            P = batch_persistence(Fv, b.ptr.tolist(), b.dl_edges, b.dl_tris)
            z = [self.ps0(P[0], G, N)[0], self.ps1(P[1], G, N)[0]]
        elif self.variant == "hact_cap":
            z = [self.ds0(hc, b.batch, G), self.ds1(hc, b.batch, G)]
        else:
            z = [self.ds0(b.pd0 / 40.0, b.pd0_batch, G), self.ds1(b.pd1 / 40.0, b.pd1_batch, G)]
        return self.head(torch.cat([r] + z, -1))


def run(ds, variant, seed, lr, epochs, out):
    tag = f"{ds}_graph_{variant}_s{seed}_lr{lr:g}"; outp = f"{out}/{tag}.json"
    if os.path.exists(outp): return
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    H = torch.load(f"{W}/cache/hact_{ds}.pt", weights_only=False)
    cache = torch.load(f"{W}/cache/{ds}.pt", weights_only=False); meta, graphs = cache["meta"], cache["graphs"]
    assert len(H) == len(graphs)
    split = json.load(open(f"{W}/splits/{ds}.json"))[str(seed)]

    def mk(i):
        r, g = H[i], graphs[i]
        d = HD(x=r["cf"].float(), edge_index=r["ce"], tf=r["tf"].float(), te=r["te"], assign_global=r["assign"],
               y=torch.tensor([r["y"]]), num_nodes=r["cf"].size(0),
               pd0=torch.as_tensor(g["pd0"]).float().reshape(-1, 2), pd1=torch.as_tensor(g["pd1"]).float().reshape(-1, 2))
        if variant == "hact_lt":
            e, t = delaunay_complex(np.asarray(g["pos"], np.float64)); d.dl_edges, d.dl_tris = e, t
        return d
    sets = {k: [mk(i) for i in split[k] if H[i]["y"] >= 0] for k in ("train", "val", "test")}
    gen = torch.Generator(); gen.manual_seed(seed)
    fb = ["tf", "pd0", "pd1"]
    L = {k: DataLoader(v, batch_size=64 if k == "train" else 128, shuffle=k == "train", follow_batch=fb, generator=gen if k == "train" else None) for k, v in sets.items()}
    dev = "cuda" if torch.cuda.is_available() else "cpu"; n_out = meta["n_graph_cls"]
    m = HACTPlus(sets["train"][0].x.size(1), sets["train"][0].tf.size(1), n_out, variant).to(dev)
    ys = torch.cat([d.y for d in sets["train"]]); cnt = torch.bincount(ys, minlength=n_out).float()
    wts = (cnt.sum() / (n_out * cnt.clamp(min=1))).to(dev)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    @torch.no_grad()
    def ev(loader):
        m.eval(); P, Y = [], []
        for b in loader:
            b = b.to(dev); P.append(m(b).argmax(-1).cpu()); Y.append(b.y.cpu())
        P, Y = torch.cat(P).numpy(), torch.cat(Y).numpy()
        return {"macro_f1": float(f1_score(Y, P, average="macro")), "bal_acc": float(balanced_accuracy_score(Y, P)), "acc": float(accuracy_score(Y, P)), "n": int(len(Y))}
    best, curve = -1, []
    for ep in range(epochs):
        m.train()
        for b in L["train"]:
            b = b.to(dev); loss = F.cross_entropy(m(b), b.y, weight=wts)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step(); v = ev(L["val"]); curve.append({"epoch": ep, "val_f1": v["macro_f1"]})
        if v["macro_f1"] > best:
            best, best_ep = v["macro_f1"], ep; st = {k: t.clone() for k, t in m.state_dict().items()}
    fin = ev(L["test"]); m.load_state_dict(st)
    res = dict(dataset=ds, task="graph", variant=variant, seed=seed, lr=lr, epochs=epochs, best_epoch=best_ep, val=ev(L["val"]), test=ev(L["test"]),
               test_final_epoch=fin, invariance={"rotation": float("nan"), "reflection": float("nan")},
               n_params=sum(p.numel() for p in m.parameters()), curve=curve, code="v3")
    os.makedirs(out, exist_ok=True); json.dump(res, open(outp, "w")); print(tag, round(best, 4), round(res["test"]["macro_f1"], 4), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset"); ap.add_argument("--variant"); ap.add_argument("--task", default="graph"); ap.add_argument("--seed", type=int)
    ap.add_argument("--lr", type=float); ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--out", default=W + "/results")
    a = ap.parse_args(); run(a.dataset, a.variant, a.seed, a.lr, a.epochs, a.out)
