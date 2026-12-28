"""Foundation-model (Phikon) baselines and FM + cell-graph-topology fusion.
Same splits / protocol as train.py: best-validation-macro-F1 checkpoint is evaluated on test.
variants:
  fm_mean      mean-pooled patch embeddings -> MLP                        (linear-probe style FM baseline)
  fm_abmil     gated attention-MIL over patch embeddings (ABMIL/CLAM)    (standard FM-MIL baseline)
  fm_cap       fm_abmil + capacity-matched invariant cell-graph network  (control: graph branch w/o topology)
  fm_ltopo     fm_abmil + LTopo (learned cell-type-aware filtration)
  fm_ltopo_type fm_abmil + LTopo (fixed per-type filtration)
  fm_ltopoctx  fm_abmil + LTopo whose filtration network also sees the FM embedding of each cell's patch
usage: fm_train.py --dataset bach2 --variant fm_ltopo --seed 0
"""
import os, json, time, argparse
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.utils import scatter, softmax
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score, roc_auc_score
from ltopo import delaunay_complex, batch_persistence, LTopoNet
from model import EquivTopoNet
W = "/path/to/EquivTopo_work"
P = 224


class FD(Data):
    def __inc__(self, key, value, *args, **kw):
        if key == "cpatch":
            return self.fm.size(0)
        return super().__inc__(key, value, *args, **kw)


def fm_source(ds):
    return "tcga" if ds.startswith("tcga") else ds.rstrip("2")


def load_fm(ds):
    src = fm_source(ds); out = {}
    for s in range(64):
        p = f"{W}/fm{os.environ.get('FM_TAG', '')}/{src}_s{s}.pt"
        if os.path.exists(p):
            out.update(torch.load(p, weights_only=False))
    return out


def mk(g, fm, n_ct, mpp, need_lt):
    ct = torch.as_tensor(g["ct"]).long().clamp(min=0)
    x = F.one_hot(ct, n_ct).float()
    pos = torch.as_tensor(g["pos"]).float()
    e = fm[g["name"]]; E = e["emb"].float(); xy = e["xy"].long()
    # patch index of every cell (patch origin grid of 224 px at 0.5 um/px)
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(xy.tolist())}
    px = (pos / mpp).long() // P * P
    cp = torch.tensor([key.get((int(a), int(b)), 0) for a, b in px.tolist()], dtype=torch.long)
    d = FD(x=x, pos=pos, edge_index=torch.as_tensor(g["edge_index"]).long(),
           geo=torch.as_tensor(g["geo"]).float(), ct=ct, fm=E, cpatch=cp, y=torch.tensor([int(g["y"])]))
    if need_lt:
        d.dl_edges, d.dl_tris = delaunay_complex(np.asarray(g["pos"], np.float64))
    return d


class ABMIL(nn.Module):
    def __init__(self, d=768, h=128):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.25))
        self.a, self.b, self.w = nn.Linear(h, h), nn.Linear(h, h), nn.Linear(h, 1)

    def forward(self, E, idx, G):
        H = self.proj(E)
        A = softmax(self.w(torch.tanh(self.a(H)) * torch.sigmoid(self.b(H))), idx, num_nodes=G)
        return scatter(A * H, idx, dim=0, dim_size=G, reduce="sum")


class FMNet(nn.Module):
    def __init__(self, variant, in_dim, n_out, n_ct, h=64, hf=128):
        super().__init__()
        self.v = variant
        D = int(os.environ.get("FM_DIM", "768"))
        if variant == "fm_mean":
            self.fmp = nn.Sequential(nn.Linear(D, hf), nn.ReLU(), nn.Dropout(0.25))
        else:
            self.fmp = ABMIL(D, hf)
        if variant in ("fm_cap", "fm_capctx"):
            self.gnet = EquivTopoNet(in_dim, n_out, variant="cap", level="graph")
            if variant == "fm_capctx":
                self.ctx = nn.Sequential(nn.Linear(int(os.environ.get("FM_DIM", "768")), 32), nn.ReLU(), nn.Linear(32, h))
        elif variant.startswith("fm_ltopo"):
            mode = "type" if variant == "fm_ltopo_type" else "learn"
            self.gnet = LTopoNet(in_dim, n_out, level="graph", mode=mode, n_ct=n_ct)
            if variant == "fm_ltopoctx":
                self.ctx = nn.Sequential(nn.Linear(int(os.environ.get("FM_DIM", "768")), 32), nn.ReLU(), nn.Linear(32, h))
        self.head = nn.Sequential(nn.LazyLinear(h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, n_out))

    def graph_feats(self, d, G):
        n = self.gnet
        if self.v == "fm_cap":
            h, g, parts, _ = n.encode(d)
            return [g] + parts
        if self.v == "fm_capctx":  # capacity-matched control that also sees the patch embedding of every cell
            h = n.embed(d.x) + self.ctx(d.fm[d.cpatch])
            src, dst = d.edge_index
            eb = n.rbf((d.pos[src] - d.pos[dst]).norm(dim=-1))
            for layer in n.layers:
                h = layer(h, eb, d.edge_index)
            g = scatter(h, d.batch, dim=0, dim_size=G, reduce="mean")
            return [g, n.ds0(h, d.batch, G), n.ds1(h, d.batch, G)]
        h = n.embed(d.x)
        if self.v == "fm_ltopoctx":
            h = h + self.ctx(d.fm[d.cpatch])
        src, dst = d.edge_index
        eb = n.rbf((d.pos[src] - d.pos[dst]).norm(dim=-1))
        for layer in n.layers:
            h = layer(h, eb, d.edge_index)
        g = scatter(h, d.batch, dim=0, dim_size=G, reduce="mean")
        Fv = n.filtration(d, h)
        Pp = batch_persistence(Fv, d.ptr.tolist(), d.dl_edges, d.dl_tris)
        N = d.pos.size(0)
        z0, _ = n.ps0(Pp[0], G, N); z1, _ = n.ps1(Pp[1], G, N)
        return [g, z0, z1]

    def forward(self, d):
        G = int(d.y.size(0))
        if self.v == "fm_mean":
            f = [self.fmp(scatter(d.fm, d.fm_batch, dim=0, dim_size=G, reduce="mean"))]
        else:
            f = [self.fmp(d.fm, d.fm_batch, G)]
        if self.v not in ("fm_mean", "fm_abmil"):
            f += self.graph_feats(d, G)
        return self.head(torch.cat(f, -1))


@torch.no_grad()
def ev(m, loader, dev):
    m.eval(); P_, Y, S = [], [], []
    for b in loader:
        b = b.to(dev); o = m(b)
        S.append(o.softmax(-1).cpu()); P_.append(o.argmax(-1).cpu()); Y.append(b.y.cpu())
    P_, Y, S = torch.cat(P_).numpy(), torch.cat(Y).numpy(), torch.cat(S).numpy()
    r = {"macro_f1": float(f1_score(Y, P_, average="macro")), "weighted_f1": float(f1_score(Y, P_, average="weighted")), "bal_acc": float(balanced_accuracy_score(Y, P_)),
         "acc": float(accuracy_score(Y, P_)), "n": int(len(Y))}
    try:
        r["auroc"] = float(roc_auc_score(Y, S[:, 1]) if S.shape[1] == 2 else roc_auc_score(Y, S, multi_class="ovr", average="macro"))
    except Exception:
        r["auroc"] = float("nan")
    return r, S, Y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset"); ap.add_argument("--variant"); ap.add_argument("--seed", type=int)
    ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=32); ap.add_argument("--out", default=W + "/results_fm" + os.environ.get("FM_TAG", ""))
    ap.add_argument("--task", default="graph"); ap.add_argument("--split", default="random")  # random: splits/<ds>.json[seed]; official: dataset's own train/val/test
    a = ap.parse_args()
    tag = f"{a.dataset}_graph_{a.variant}_s{a.seed}_lr{a.lr:g}" + ("" if a.split == "random" else "_" + a.split)
    outp = f"{a.out}/{tag}.json"
    if os.path.exists(outp):
        print("exists", tag); return
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    cache = torch.load(f"{W}/cache/{a.dataset}.pt", weights_only=False)
    meta, graphs = cache["meta"], cache["graphs"]
    if a.split == "official":
        split = {k: [i for i, g in enumerate(graphs) if str(g.get("official_split", "")).lower().startswith(k)] for k in ("train", "val", "test")}
        print({k: len(v) for k, v in split.items()})
    else:
        split = json.load(open(f"{W}/splits/{a.dataset}.json"))[str(a.seed)]
    fm = load_fm(a.dataset)
    need_lt = a.variant.startswith("fm_ltopo")
    sets = {k: [mk(graphs[i], fm, meta["n_ct"], meta["mpp"], need_lt) for i in split[k] if graphs[i]["y"] >= 0]
            for k in ("train", "val", "test")}
    fb = ["fm"]
    gen = torch.Generator(); gen.manual_seed(a.seed)
    L = {k: DataLoader(v, batch_size=a.bs if k == "train" else 128, shuffle=k == "train", follow_batch=fb,
                       generator=gen if k == "train" else None) for k, v in sets.items()}
    dev = "cpu"; n_out = meta["n_graph_cls"]
    m = FMNet(a.variant, sets["train"][0].x.size(1), n_out, meta["n_ct"]).to(dev)
    with torch.no_grad():
        m.eval(); m(next(iter(L["val"])))  # materialise lazy layers
    ys = torch.cat([d.y for d in sets["train"]]); cnt = torch.bincount(ys, minlength=n_out).float()
    wts = cnt.sum() / (n_out * cnt.clamp(min=1))
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, best_ep, st, curve = -1, -1, None, []
    t0 = time.time()
    for ep in range(a.epochs):
        m.train()
        for b in L["train"]:
            loss = F.cross_entropy(m(b), b.y, weight=wts)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
        sch.step()
        v, _, _ = ev(m, L["val"], dev); curve.append(v["macro_f1"])
        if v["macro_f1"] > best:
            best, best_ep = v["macro_f1"], ep; st = {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(st)
    val, _, _ = ev(m, L["val"], dev); test, S, Y = ev(m, L["test"], dev)
    names = [graphs[i]["name"] for i in split["test"] if graphs[i]["y"] >= 0]
    res = dict(dataset=a.dataset, task="graph", variant=a.variant, seed=a.seed, lr=a.lr, epochs=a.epochs, split=a.split,
               best_epoch=best_ep, val=val, test=test, curve=curve, n_params=sum(p.numel() for p in m.parameters()),
               secs=time.time() - t0, test_names=names, test_prob=S.tolist(), test_y=Y.tolist())
    os.makedirs(a.out, exist_ok=True); json.dump(res, open(outp, "w"))
    print(tag, round(best, 4), round(test["macro_f1"], 4), round(test["auroc"], 4), flush=True)


if __name__ == "__main__":
    main()
