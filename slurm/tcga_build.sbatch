#!/bin/bash
#SBATCH -J equivTopo_tcgabuild
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 08:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo; set -e
export OMP_NUM_THREADS=1
./py -u hnx2npz.py tcga
for ds in tcga_msi tcga_imm; do ./py -u build.py --dataset $ds --workers 70 2>&1 | grep --line-buffered -v -i warn > logs/build_$ds.log & done; wait
./py extsplits.py 10 tcga_msi tcga_imm
./py - <<'PY'
import torch,collections
for ds in ['tcga_msi','tcga_imm']:
    g=torch.load(f'/path/to/EquivTopo_work/cache/{ds}.pt',weights_only=False)['graphs']
    P={}; [P.setdefault(x['group'],x['y']) for x in g]
    print(ds,'tiles',len(g),'patients',len(P),'labels',collections.Counter(P.values()))
PY
echo TCGA_BUILD_DONE
