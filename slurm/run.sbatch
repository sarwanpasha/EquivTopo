#!/bin/bash
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
# generic wrapper: sbatch -J equivTopo_x -t HH:MM:SS run.sbatch script.sh
cd $HOME/EquivTopo
export W=/path/to/EquivTopo_work OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 P=128
export HNX=$W/hnx/bin/python LD_LIBRARY_PATH=$W/hnx/lib:$LD_LIBRARY_PATH
bash $1; echo RUN_DONE $1
