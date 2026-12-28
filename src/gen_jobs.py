"""Write jobs_<dataset>.txt for run_pack.py."""
import sys
TASKS = {"pannuke": ["graph", "node"], "monusac": ["graph", "node"], "monuseg": ["graph"], "lizard": ["node"], "nucls": ["node"]}
VARIANTS = ["equiv", "topo", "topo_h0", "topo_h1", "topo_shuf", "cap", "geo", "dh", "gat", "equiv+stats", "topo+stats"]
SEEDS = range(7); LRS = ["0.001", "0.0003"]
for ds in (sys.argv[1:] or TASKS):
    with open(f"jobs_{ds}.txt", "w") as f:
        for s in SEEDS:
            for lr in LRS:
                for t in TASKS[ds]:
                    for v in VARIANTS:
                        f.write(f"--dataset {ds} --task {t} --variant {v} --seed {s} --lr {lr}\n")
    print(ds, len(TASKS[ds]) * len(VARIANTS) * 7 * len(LRS))
