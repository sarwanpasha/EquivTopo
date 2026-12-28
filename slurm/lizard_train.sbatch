#!/bin/bash
#SBATCH -J equivTopo_lizard_train
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 10:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
LD_LIBRARY_PATH=/path/to/EquivTopo_work/env/lib:$LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= /path/to/EquivTopo_work/env/bin/python run_pack.py jobs_lizard.txt --shard ${SHARD} --nshard ${NSHARD} --par 48 --threads 3
