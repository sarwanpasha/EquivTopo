#!/bin/bash
#SBATCH -J equivTopo_build
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 12:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
for ds in ${DATASETS:-monuseg monusac nucls pannuke lizard}; do
  [ -f /path/to/EquivTopo_work/cache/$ds.pt ] && { echo "skip $ds (cached)"; continue; }
  echo "===== $ds $(date)"
  ./py -u build.py --dataset $ds --workers ${WORKERS:-128} 2>&1 | grep --line-buffered -v -i warn
done
echo BUILD_DONE
