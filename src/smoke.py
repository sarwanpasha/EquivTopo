"""Synthetic smoke test: featurizer + every variant x level for 2 epochs."""
import os, sys, json, subprocess, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build
W = build.W
rng = np.random.RandomState(0)
items = []
for i in range(120):
    n = rng.randint(10, 80)
    lab = i % 3
    if lab == 0:   pos = rng.rand(n, 2) * 64
    elif lab == 1: th = rng.rand(n) * 2 * np.pi; pos = 32 + np.stack([np.cos(th), np.sin(th)], 1) * (20 + rng.randn(n, 1)); 
    else:          pos = np.concatenate([rng.randn(n // 2, 2) * 4 + 15, rng.randn(n - n // 2, 2) * 4 + 50])
    ct = rng.randint(0, 3, n)
    items.append((pos, ct, ct, lab, f"g{i // 4}", {}))
graphs = [g for g in map(build.finish, items) if g is not None]
meta = dict(name="synth", n_ct=3, n_node_cls=3, n_graph_cls=3, dmax=40.0)
os.makedirs(W + "/cache", exist_ok=True); os.makedirs(W + "/splits", exist_ok=True)
torch.save({"meta": meta, "graphs": graphs}, W + "/cache/synth.pt")
json.dump(build.make_splits(graphs, "synth"), open(W + "/splits/synth.json", "w"))
print("synth graphs", len(graphs), "pd1 sizes", [len(g["pd1"]) for g in graphs[:6]])
variants = ["equiv", "topo", "topo_h0", "topo_h1", "topo_shuf", "cap", "geo", "dh", "gat", "equiv+stats", "topo+stats"]
ok = True
for lvl in ("graph", "node"):
    for v in variants:
        r = subprocess.run([sys.executable, "train.py", "--dataset", "synth", "--task", lvl, "--variant", v, "--seed", "0",
                            "--epochs", "2", "--out", W + "/results_smoke"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
        last = (r.stdout.strip().splitlines() or [""])[-1]
        if r.returncode != 0:
            ok = False; print("FAIL", lvl, v, r.stderr[-800:])
        else:
            res = json.load(open(f"{W}/results_smoke/synth_{lvl}_{v}_s0_lr0.001.json"))
            print("OK", lvl, v, "params", res["n_params"], "inv", {k: f"{x:.1e}" for k, x in res["invariance"].items()}, last)
print("SMOKE_OK" if ok else "SMOKE_FAIL")
