#!/bin/bash
#SBATCH -J equivTopo_lizdiag
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 00:30:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
timeout 1500 ./py -u - <<'EOF'
import time, glob, numpy as np, build
base = glob.glob(build.D + "/lizard/**/lizard_mitosis/fold_0", recursive=True)[0]
p = base + "/train_lab.npy"
t = time.time(); lab = np.load(p, mmap_mode="r"); print("shape", lab.shape, lab.dtype, "%.1fs" % (time.time()-t), flush=True)
t = time.time(); a = np.asarray(lab[0]); print("read tile %.2fs" % (time.time()-t), "inst max", a[...,0].max(), "classes", np.unique(a[...,1]), flush=True)
t = time.time(); r = [build._lizard_tile((p, i)) for i in range(20)]; print("20 tiles serial %.1fs" % (time.time()-t), [len(x[0]) for x in r if x], flush=True)
from multiprocessing import Pool
t = time.time()
with Pool(32) as pool: r2 = list(pool.imap(build._lizard_tile, [(p, i) for i in range(200)], chunksize=4))
print("200 tiles pool32 %.1fs" % (time.time()-t), flush=True)
c = r[0][0] * 0.5
t = time.time(); f = build.featurize(np.asarray(c, np.float64)); print("featurize n=%d %.2fs h0=%d h1=%d" % (len(c), time.time()-t, len(f["pd0"]), len(f["pd1"])), flush=True)
from sklearn.neighbors import NearestNeighbors
nn = np.median(np.concatenate([NearestNeighbors(n_neighbors=2).fit(x[0]).kneighbors(x[0])[0][:,1] for x in r if x and len(x[0])>2])); print("median NN px", nn, flush=True)
EOF
echo DIAG_DONE
