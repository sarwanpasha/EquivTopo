#!/bin/bash
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 03:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
# frozen post-segmentation pipeline for a new TCGA cohort (DS)
cd $HOME/EquivTopo
export OMP_NUM_THREADS=1 P=128
./py hnx2npz.py $DS 2>&1 | tail -1
./py ${DS}_labels.py
./py ${DS}_topofeat.py 2>&1 | tail -1
./py hole_fill.py $DS 2>&1 | tail -2
./py holes_assoc.py $DS > ${DS}_holes_out.txt 2>&1
./py surv_assoc.py $DS > ${DS}_surv_out.txt 2>&1
echo POST_DONE
