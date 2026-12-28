# Patient-level evaluation for TCGA tile-graph models: mean of tile probabilities per patient on the test split.
# Usage: ./py tcga_eval.py <dataset> [variant ...]   (models saved by train.py with SAVE_MODEL=1)
import sys, os, glob, json, numpy as np, torch
import train as T
from model import build_model
from ltopo import LTopoNet
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score

W = T.W
ds = sys.argv[1]
want = set(sys.argv[2:])
cache = torch.load(f"{W}/cache/{ds}.pt", weights_only=False)
meta, graphs = cache["meta"], cache["graphs"]
splits = json.load(open(f"{W}/splits/{ds}.json"))
os.makedirs(f"{W}/results_patient", exist_ok=True)


def patient_probs(model, idx):
    data = [T.to_data(graphs[i], "graph", False, meta["n_ct"]) for i in idx]
    P = []
    with torch.no_grad():
        for b in DataLoader(data, batch_size=64, follow_batch=["pd0", "pd1"]):
            P.append(torch.softmax(model(b), -1)[:, 1])
    P = torch.cat(P).numpy()
    pat = {}
    for i, p in zip(idx, P):
        pat.setdefault(graphs[i]["group"], []).append((p, graphs[i]["y"]))
    ids = sorted(pat)
    return ids, np.array([np.mean([p for p, _ in pat[k]]) for k in ids]), np.array([pat[k][0][1] for k in ids])


for f in sorted(glob.glob(f"{W}/models/{ds}_graph_*_s*_lr*.pt")):
    tag = os.path.basename(f)[:-3]
    var = tag.split("_graph_")[1].rsplit("_s", 1)[0]
    seed = int(tag.rsplit("_s", 1)[1].split("_")[0])
    out = f"{W}/results_patient/{tag}.json"
    if (want and var not in want) or (os.path.exists(out) and os.path.getmtime(out) > os.path.getmtime(f)):
        continue
    ck = torch.load(f, weights_only=False)
    T.LT = var.startswith("ltopo")
    if T.LT:
        mode = {"ltopo": "learn", "ltopo_type": "type", "ltopo_geo": "geo"}[var]
        model = LTopoNet(ck["in_dim"], ck["n_out"], level="graph", mode=mode, n_ct=meta["n_ct"], dmax=meta.get("dmax", 40.0))
    else:
        model = build_model(var, ck["in_dim"], ck["n_out"], "graph", dmax=meta.get("dmax", 40.0))
    model.load_state_dict(ck["state"]); model.eval()
    sp = splits[str(seed)]
    keep = lambda L: [i for i in L if graphs[i]["y"] >= 0]
    _, pv, yv = patient_probs(model, keep(sp["val"]))
    ids, pt, yt = patient_probs(model, keep(sp["test"]))
    th = max(np.unique(pv), key=lambda t: balanced_accuracy_score(yv, (pv >= t).astype(int))) if len(set(yv)) > 1 else 0.5
    res = dict(dataset=ds, variant=var, seed=seed, n_test_patients=len(ids), n_pos=int(yt.sum()),
               auroc=float(roc_auc_score(yt, pt)) if len(set(yt)) > 1 else float("nan"),
               val_auroc=float(roc_auc_score(yv, pv)) if len(set(yv)) > 1 else float("nan"),
               bal_acc=float(balanced_accuracy_score(yt, (pt >= th).astype(int))),
               macro_f1=float(f1_score(yt, (pt >= th).astype(int), average="macro")),
               bal_acc_05=float(balanced_accuracy_score(yt, (pt >= 0.5).astype(int))), threshold=float(th))
    json.dump(res, open(out, "w"))
    print(tag, {k: round(v, 3) if isinstance(v, float) else v for k, v in res.items() if k in ("auroc", "bal_acc", "macro_f1", "n_test_patients", "n_pos")}, flush=True)
