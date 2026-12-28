#!/bin/bash
#SBATCH -J equivTopo_synscale_gen
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 02:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
./py -u synring.py 800 256 2>&1 | grep -v -i warn | tail -3
./py -u synring.py 800 384 2>&1 | grep -v -i warn | tail -3
echo GEN_DONE
