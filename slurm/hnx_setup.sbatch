#!/bin/bash
#SBATCH -J equivTopo_hnx_setup
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 02:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
set -x
W=/path/to/EquivTopo_work; cd $W
export MAMBA_ROOT_PREFIX=$W/mamba
[ -x $W/hnx/bin/python ] || $W/bin/micromamba create -y -p $W/hnx -c conda-forge python=3.11 openslide pip numpy scipy scikit-image scikit-learn pandas zarr=2.16 numcodecs tifffile h5py networkx shapely opencv tqdm toml pillow imagecodecs
P=$W/hnx/bin/python
$P -m pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cu126
$P -m pip install --no-cache-dir "timm==1.0.30" geojson albumentations openslide-python || true
$P -m pip install --no-cache-dir --no-deps "segmentation-models-pytorch==0.1.0" pretrainedmodels efficientnet-pytorch || true
$P -m pip install --no-cache-dir openslide-bin || true
[ -d $W/hover_next_inference ] || git clone https://github.com/digitalpathologybern/hover_next_inference.git $W/hover_next_inference
cd $W/hover_next_inference
for m in lizard_convnextv2_large pannuke_convnextv2_tiny_1; do [ -d $m ] || { wget -q "https://zenodo.org/records/10635618/files/$m.zip?download=1" -O $m.zip && unzip -q -o $m.zip && rm $m.zip; }; done
ls
grep -h -E '^(import|from) ' *.py src/*.py src/*/*.py 2>/dev/null | sort | uniq -c | sort -rn | head -60
LD_LIBRARY_PATH=$W/hnx/lib $P -c "import torch, timm, zarr, cv2, openslide; print('core ok', torch.__version__, torch.cuda.is_available())"
LD_LIBRARY_PATH=$W/hnx/lib $P main.py --help 2>&1 | tail -60
echo HNX_SETUP_DONE
