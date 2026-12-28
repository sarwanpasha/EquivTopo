"""Train one (dataset, task, variant, seed, lr) configuration; write one JSON.

Checkpoint rule (fixed in advance): the epoch with the best validation macro-F1
(earliest on ties) is selected; test metrics are reported at that epoch.
Splits come from splits/<dataset>.json (group-aware, regenerated per seed).
"""
import os, json, time, argparse, random, numpy as np, torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import f1_score, balanced_accuracy_score, accuracy_score
from model import build_model, n_params

W = "/path/to/EquivTopo_work"


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


LT = False


def to_data(g, level, hide_types, n_ct):
    n = len(g["pos"])
    if hide_types or n_ct == 0:
        x = torch.ones(n, 1)
    else:
        ct = torch.as_tensor(g["ct"]).long().clamp(min=0)
        x = F.one_hot(ct, n_ct).float()
    d = Data(x=x, pos=torch.as_tensor(g["pos"]).float(),
             edge_index=torch.as_tensor(g["edge_index"]).long(),
             pd0=torch.as_tensor(g["pd0"]).float().reshape(-1, 2),
             pd1=torch.as_tensor(g["pd1"]).float().reshape(-1, 2),
             dh=torch.as_tensor(g["dh"]).float()[None],
             geo=torch.as_tensor(g["geo"]).float(),
             stats=torch.as_tensor(g["stats"]).float()[None],
             ct=torch.as_tensor(g["ct"]).long())
    if LT:
        from ltopo import delaunay_complex
        e, tr = delaunay_complex(np.asarray(g["pos"], np.float64))
        d.dl_edges, d.dl_tris = e, tr
    if level == "graph":
        d.y = torch.tensor([int(g["y"])])
    else:
        d.y = torch.as_tensor(g["node_y"]).long()
    return d


@torch.no_grad()
def evaluate(model, loader, level, dev):
    model.eval(); P, Y = [], []
    for b in loader:
        b = b.to(dev); out = model(b)
        y = b.y
        if level == "node":
            m = y >= 0; out, y = out[m], y[m]
        P.append(out.argmax(-1).cpu()); Y.append(y.cpu())
    P = torch.cat(P).numpy(); Y = torch.cat(Y).numpy()
    return {"macro_f1": float(f1_score(Y, P, average="macro")),
            "bal_acc": float(balanced_accuracy_score(Y, P)),
            "acc": float(accuracy_score(Y, P)), "n": int(len(Y))}


@torch.no_grad()
def invariance_errors(model, loader, dev, n_trials=8):
    model.eval(); b = next(iter(loader)).to(dev)
    base = model(b); errs = {"rotation": 0.0, "reflection": 0.0}
    for t in range(n_trials):
        th = float(np.random.uniform(0, 2 * np.pi)); c, s = np.cos(th), np.sin(th)
        for kind, R in (("rotation", [[c, -s], [s, c]]), ("reflection", [[c, s], [s, -c]])):
            R = torch.tensor(R, dtype=torch.float32, device=dev)
            b2 = b.clone()
            b2.pos = b.pos @ R.T + (torch.rand(1, 2, device=dev) * 100 - 50)
            errs[kind] = max(errs[kind], float((model(b2) - base).abs().max()))
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset"); ap.add_argument("--task", choices=["graph", "node"])
    ap.add_argument("--variant"); ap.add_argument("--seed", type=int)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=64); ap.add_argument("--out", default=W + "/results")
    a = ap.parse_args()
    tag = f"{a.dataset}_{a.task}_{a.variant}_s{a.seed}_lr{a.lr:g}"
    outp = os.path.join(a.out, tag + ".json")
    if os.path.exists(outp):
        print("exists", outp); return
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(a.seed)
    cache = torch.load(f"{W}/cache/{a.dataset}.pt", weights_only=False)
    meta, graphs = cache["meta"], cache["graphs"]
    split = json.load(open(f"{W}/splits/{a.dataset}.json"))[str(a.seed)]
    level = a.task
    hide = level == "node"  # per-cell task: cell types are the target, never an input
    n_out = meta["n_node_cls"] if level == "node" else meta["n_graph_cls"]

    def keep(i):
        g = graphs[i]
        return (g["y"] >= 0) if level == "graph" else (np.asarray(g["node_y"]) >= 0).any()

    idx = {k: [i for i in split[k] if keep(i)] for k in ("train", "val", "test")}
    base_variant = a.variant.replace("+stats", "")
    global LT
    LT = base_variant.startswith("ltopo")
    if base_variant == "topo_shuf":  # fixed permutation of diagrams within each split
        rng = np.random.RandomState(1000 + a.seed)
        perm = {}
        for k in idx:
            src = list(idx[k]); dst = list(rng.permutation(src)); perm.update(dict(zip(src, dst)))
    sets = {}
    for k in idx:
        L = []
        for i in idx[k]:
            d = to_data(graphs[i], level, hide, meta["n_ct"])
            if base_variant == "topo_shuf":
                j = perm[i]
                d.pd0 = torch.as_tensor(graphs[j]["pd0"]).float().reshape(-1, 2)
                d.pd1 = torch.as_tensor(graphs[j]["pd1"]).float().reshape(-1, 2)
            L.append(d)
        sets[k] = L
    fb = ["pd0", "pd1"]
    g = torch.Generator(); g.manual_seed(a.seed)
    tr = DataLoader(sets["train"], batch_size=a.bs, shuffle=True, follow_batch=fb, generator=g)
    va = DataLoader(sets["val"], batch_size=256, follow_batch=fb)
    te = DataLoader(sets["test"], batch_size=256, follow_batch=fb)
    in_dim = sets["train"][0].x.shape[1]
    if LT:
        from ltopo import LTopoNet
        mode = {"ltopo": "learn", "ltopo_type": "type", "ltopo_geo": "geo"}[base_variant]
        model = LTopoNet(in_dim, n_out, level=level, mode=mode, n_ct=meta["n_ct"], dmax=meta.get("dmax", 40.0)).to(dev)
    else:
        model = build_model(a.variant, in_dim, n_out, level, dmax=meta.get("dmax", 40.0)).to(dev)
    ys = torch.cat([d.y for d in sets["train"]]); ys = ys[ys >= 0]
    cnt = torch.bincount(ys, minlength=n_out).float()
    wts = (cnt.sum() / (n_out * cnt.clamp(min=1))).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    curve, best, best_state = [], -1.0, None
    t0 = time.time()
    for ep in range(a.epochs):
        model.train(); tot = 0.0
        for b in tr:
            b = b.to(dev); out = model(b)
            loss = F.cross_entropy(out, b.y, weight=wts, ignore_index=-1)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); tot += float(loss)
        sched.step()
        v = evaluate(model, va, level, dev)
        curve.append({"epoch": ep, "loss": tot / max(1, len(tr)), "val_f1": v["macro_f1"]})
        if v["macro_f1"] > best:
            best = v["macro_f1"]; best_ep = ep
            best_state = {k: t.detach().clone() for k, t in model.state_dict().items()}
    final_test = evaluate(model, te, level, dev)
    model.load_state_dict(best_state)
    res = {"dataset": a.dataset, "task": level, "variant": a.variant, "seed": a.seed, "lr": a.lr,
           "epochs": a.epochs, "best_epoch": best_ep, "val": evaluate(model, va, level, dev),
           "test": evaluate(model, te, level, dev), "test_final_epoch": final_test,
           "invariance": invariance_errors(model, te, dev), "n_params": n_params(model),
           "n_train": len(sets["train"]), "n_val": len(sets["val"]), "n_test": len(sets["test"]),
           "curve": curve, "seconds": time.time() - t0, "code": "v3"}
    json.dump(res, open(outp, "w"))
    if os.environ.get("SAVE_MODEL"):  # interpretability runs only; default off
        os.makedirs(W + "/models", exist_ok=True)
        torch.save({"state": best_state, "in_dim": in_dim, "n_out": n_out, "args": vars(a)}, f"{W}/models/{tag}.pt")
    print(tag, "val", round(best, 4), "test", round(res["test"]["macro_f1"], 4), "ep", best_ep, f"{res['seconds']:.0f}s")


if __name__ == "__main__":
    main()
