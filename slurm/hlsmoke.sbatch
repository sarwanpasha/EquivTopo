#!/bin/bash
#SBATCH -J equivTopo_hlsmoke
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 01:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
export OMP_NUM_THREADS=8
R=/path/to/EquivTopo_work/results_smoke_hl; rm -rf $R
ls -la /path/to/EquivTopo_work/cache/hact_*.pt
for ds in monuseg pannuke; do for v in hact_lt hact_cap hact_topo; do
  ./py -u hact_lt.py --dataset $ds --variant $v --seed 0 --lr 0.001 --epochs 1 --out $R 2>&1 | grep -v -i warn | tail -3 &
done; done
wait
ls $R
echo HLSMOKE_DONE
