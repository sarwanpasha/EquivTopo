#!/bin/bash
#SBATCH -J equivTopo_train
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gh
#SBATCH -N 1 -n 1
#SBATCH -t 24:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
# usage: sbatch --export=JOBS=jobs_main.txt,SHARD=0,NSHARD=4,PAR=24 train_pack.sbatch
cd $HOME/EquivTopo
LD_LIBRARY_PATH=/path/to/EquivTopo_work/env/lib:$LD_LIBRARY_PATH /path/to/EquivTopo_work/env/bin/python run_pack.py ${JOBS} --shard ${SHARD:-0} --nshard ${NSHARD:-1} --par ${PAR:-24}
