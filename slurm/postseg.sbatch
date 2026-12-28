#!/bin/bash
#SBATCH -J equivTopo_postseg
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 03:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
./py -u hnx2npz.py bach bracs 2>&1 | grep -v -i warn
for ds in bach bach2 bracs bracs2; do rm -f /path/to/EquivTopo_work/cache/$ds.pt; echo "===== $ds"; ./py -u build.py --dataset $ds --workers 128 2>&1 | grep --line-buffered -v -i warn | grep -v featurized; done
./py - <<'EOF'
import torch, numpy as np
for ds in ("bach", "bracs"):
    g = torch.load(f"/path/to/EquivTopo_work/cache/{ds}.pt", weights_only=False)["graphs"]
    n = np.array([len(x["pos"]) for x in g]); print(ds, "nuclei per graph: median", int(np.median(n)), "p90", int(np.percentile(n, 90)), "max", int(n.max()), "total", int(n.sum()))
EOF
echo POSTSEG_DONE
