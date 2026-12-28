#!/bin/bash
#SBATCH -J equivTopo_trainCPU
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 48:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
until [ -f /path/to/EquivTopo_work/cache/pannuke.pt ] || [ -f /path/to/EquivTopo_work/cache/monusac.pt ]; do sleep 120; done
LD_LIBRARY_PATH=/path/to/EquivTopo_work/env/lib:$LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= /path/to/EquivTopo_work/env/bin/python run_pack.py ${JOBS} --reverse --par ${PAR:-48} --threads 3
