#!/bin/bash
#SBATCH -J equivTopo_lizdiag2
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 00:30:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
timeout 1500 ./py -u - <<'EOF'
import time, glob, numpy as np, gudhi, build
base = glob.glob(build.D + "/lizard/**/lizard_mitosis/fold_0", recursive=True)[0]
p = base + "/train_lab.npy"
r = [build._lizard_tile((p, i)) for i in range(20)]
pts = [x[0] * 0.5 for x in r if x]
dense = max(pts, key=len); small = pts[0]
build.featurize(small.astype(np.float64))  # warm imports
for name, P in (("small", small), ("dense", dense)):
    t = time.time(); f = build.featurize(P.astype(np.float64)); print(name, len(P), "featurize(current) %.2fs" % (time.time()-t), len(f["pd0"]), len(f["pd1"]), flush=True)
    for it in (10, 50):
        t = time.time(); st = gudhi.RipsComplex(points=P, max_edge_length=40.0).create_simplex_tree(max_dimension=1); st.collapse_edges(nb_iterations=it); st.expansion(2); st.compute_persistence(); d1 = st.persistence_intervals_in_dimension(1)
        print("  rips collapse", it, "%.2fs" % (time.time()-t), "h1", len(d1), flush=True)
    t = time.time(); ac = gudhi.AlphaComplex(points=P).create_simplex_tree(max_alpha_square=20.0**2); ac.compute_persistence(); a1 = ac.persistence_intervals_in_dimension(1)
    print("  alpha %.3fs" % (time.time()-t), "h1", len(a1), flush=True)
EOF
echo DIAG2_DONE
