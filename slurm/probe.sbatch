#!/bin/bash
#SBATCH -A YOUR_ALLOCATION
#SBATCH -J equivTopo_probe
#SBATCH -p gh-dev
#SBATCH -N 1 -n 1
#SBATCH -t 00:15:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
echo HOST $(hostname); nvidia-smi --query-gpu=name,memory.total --format=csv
uname -m; module list 2>&1 | tail -5
module avail 2>&1 | grep -i -E 'python|cuda|conda|gcc|nvidia' | head -20
which python3 conda mamba micromamba 2>/dev/null; python3 --version
ls /path/to/scratch/pip_packages | head; ls $WORK/../ 2>/dev/null | head
for u in https://pypi.org/simple/torch/ https://download.pytorch.org/whl/cu126 https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke https://huggingface.co https://zenodo.org https://api.gdc.cancer.gov/status https://github.com; do
  echo "$u -> $(curl -s -o /dev/null -w '%{http_code}' -m 20 $u)"; done
df -h $WORK $SCRATCH $HOME | cat
pip3 list 2>/dev/null | grep -i -E 'torch|gudhi|geometric|numpy' 
ls /path/to/scratch/apptainer_cache | head
