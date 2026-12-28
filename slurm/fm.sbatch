#!/bin/bash
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 08:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
# usage: sbatch -J equivTopo_fm_<src><i> --export=ALL,SRC=bracs,NODE=0,NNODE=4 fm.sbatch
cd $HOME/EquivTopo
export HF_HOME=/path/to/EquivTopo_work/hf HF_HUB_OFFLINE=1
PPN=${PPN:-4}; THR=$((144 / PPN)); NSH=$((NNODE * PPN))
for j in $(seq 0 $((PPN - 1))); do
  s=$((NODE * PPN + j)); c0=$((j * THR)); c1=$((c0 + THR - 1))
  OMP_NUM_THREADS=$THR THR=$THR taskset -c $c0-$c1 ./py -u fm_extract.py $SRC $s $NSH > logs/fm_${SRC}_${s}.log 2>&1 &
done
wait; echo FM_DONE
