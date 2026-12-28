#!/bin/bash
#SBATCH -J equivTopo_env
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gh-dev
#SBATCH -N 1 -n 1
#SBATCH -t 01:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
set -x
W=/path/to/EquivTopo_work
mkdir -p $W && cd $W
export MAMBA_ROOT_PREFIX=$W/mamba
if [ ! -x $W/bin/micromamba ]; then
  curl -Ls https://micro.mamba.pm/api/micromamba/linux-aarch64/latest | tar -xvj bin/micromamba
fi
$W/bin/micromamba create -y -p $W/env -c conda-forge python=3.11 gudhi numpy scipy pandas scikit-learn h5py scikit-image tqdm pip statsmodels matplotlib
P=$W/env/bin/python
$P -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
$P -m pip install --no-cache-dir torch_geometric huggingface_hub gdown tifffile pyarrow
$P - <<'EOF'
import torch, gudhi, torch_geometric, numpy as np
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
print("gudhi", gudhi.__version__, "pyg", torch_geometric.__version__)
from torch_geometric.nn import knn_graph
x = torch.randn(100,2).cuda(); print("knn ok", knn_graph(x,6).shape)
st = gudhi.RipsComplex(points=np.random.rand(50,2)).create_simplex_tree(max_dimension=2); st.compute_persistence(); print("rips ok", len(st.persistence()))
EOF
echo ENV_DONE
