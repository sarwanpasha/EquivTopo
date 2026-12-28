#!/bin/bash
#SBATCH -J equivTopo_smoke
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gh-dev
#SBATCH -N 1 -n 1
#SBATCH -t 00:30:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
rm -rf /path/to/EquivTopo_work/results_smoke
chmod +x py; ./py -c "import torch,gudhi,torch_geometric;print(torch.__version__,torch.cuda.is_available(),gudhi.__version__,torch_geometric.__version__)"
./py smoke.py
