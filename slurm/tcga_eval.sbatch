#!/bin/bash
#SBATCH -J equivTopo_tcgaeval
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 06:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo; export OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=
for ds in tcga_msi tcga_imm; do for v in ltopo ltopo_type ltopo_geo cap geo topo equiv; do ./py -u tcga_eval.py $ds $v > logs/tcgaeval_${ds}_$v.log 2>&1 & done; done; wait; echo EVAL_DONE
