#!/bin/bash
#SBATCH -J equivTopo_interp
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 16:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
W=/path/to/EquivTopo_work; export SAVE_MODEL=1 OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 CUDA_VISIBLE_DEVICES=
for job in "bach2 ltopo_type 0" "bach2 ltopo_type 1" "bach2 ltopo_type 2" "bach2 ltopo 0" "bracs2 ltopo_type 0" "bracs ltopo 0" "bach ltopo_type 0"; do
  set -- $job
  ( ./py -u train.py --dataset $1 --task graph --variant $2 --seed $3 --lr 0.001 --out $W/results_interp && ./py -u interp.py $1 $2 $3 6 ) > logs/interp_$1_$2_s$3.log 2>&1 &
done
wait; echo INTERP_DONE
