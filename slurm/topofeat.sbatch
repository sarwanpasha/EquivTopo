#!/bin/bash
#SBATCH -J equivTopo_topofeat
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 02:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo; export OMP_NUM_THREADS=1
./py -u tcga_topofeat.py
