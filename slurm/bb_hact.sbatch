#!/bin/bash
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
for ds in bach bach2 bracs bracs2; do [ -f /path/to/EquivTopo_work/cache/hact_$ds.pt ] || OMP_NUM_THREADS=36 MKL_NUM_THREADS=36 ./py -u hact.py --extract $ds > logs/hact_extract_$ds.log 2>&1 & done; wait
export OMP_NUM_THREADS=36
for ds in bach bach2 bracs bracs2; do ./py -u hact.py --train $ds > logs/hact_train_$ds.log 2>&1 & done
wait
LD_LIBRARY_PATH=/path/to/EquivTopo_work/env/lib:$LD_LIBRARY_PATH CUDA_VISIBLE_DEVICES= /path/to/EquivTopo_work/env/bin/python run_pack.py jobs_bbhlt.txt --shard 0 --nshard 1 --par 24 --threads 6
echo BBHACT_DONE
