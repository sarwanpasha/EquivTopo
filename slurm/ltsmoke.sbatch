#!/bin/bash
#SBATCH -J equivTopo_ltsmoke
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 01:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
export OMP_NUM_THREADS=4
R=/path/to/EquivTopo_work/results_smoke_lt; rm -rf $R
./py -u synring.py 1200
for v in ltopo ltopo_type ltopo_geo topo geo; do
  ./py -u train.py --dataset synring --task graph --variant $v --seed 0 --epochs 3 --out $R 2>&1 | grep -v -i warn | tail -2 &
done
./py -u train.py --dataset synring --task node --variant ltopo --seed 0 --epochs 2 --out $R 2>&1 | grep -v -i warn | tail -2 &
./py -u train.py --dataset pannuke --task node --variant ltopo --seed 0 --epochs 1 --out $R 2>&1 | grep -v -i warn | tail -3 &
./py -u train.py --dataset monusac --task graph --variant ltopo_type --seed 0 --epochs 1 --out $R 2>&1 | grep -v -i warn | tail -3 &
wait
./py - <<'EOF'
import json, glob
for f in sorted(glob.glob('/path/to/EquivTopo_work/results_smoke_lt/*.json')):
    r = json.load(open(f)); print(f.split('/')[-1], 'params', r['n_params'], 'test', round(r['test']['macro_f1'],3), 'inv', {k: '%.1e' % v for k, v in r['invariance'].items()}, '%.0fs' % r['seconds'])
EOF
echo LTSMOKE_DONE
