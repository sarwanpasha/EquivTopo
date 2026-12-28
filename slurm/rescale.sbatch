#!/bin/bash
#SBATCH -J equivTopo_rescale
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 02:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
./py -u rescale.py
echo RESCALE_DONE
