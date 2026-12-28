#!/bin/bash
#SBATCH -J equivTopo_tcgatiles
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 04:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
W=/path/to/EquivTopo_work; export OMP_NUM_THREADS=1 LD_LIBRARY_PATH=$W/hnx/lib:$LD_LIBRARY_PATH
$W/hnx/bin/python -u tcga_tiles.py
