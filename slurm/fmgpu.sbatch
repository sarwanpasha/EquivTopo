#!/bin/bash
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gh
#SBATCH -N 1 -n 1
#SBATCH -t 08:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
# usage: sbatch -J equivTopo_fmg_<src> --export=ALL,SRC=bracs,FM_MODEL=owkin/phikon-v2,FM_TAG=_pv2 fmgpu.sbatch
cd $HOME/EquivTopo
export HF_HOME=/path/to/EquivTopo_work/hf HF_HUB_OFFLINE=1 THR=32
./py -c "import torch;print('cuda', torch.cuda.is_available())"
./py -u fm_extract.py $SRC 0 1
