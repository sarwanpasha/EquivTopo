#!/bin/bash
#SBATCH -J equivTopo_hnx_test
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gh-dev
#SBATCH -N 1 -n 1
#SBATCH -t 01:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
W=/path/to/EquivTopo_work; P=$W/hnx/bin/python; export LD_LIBRARY_PATH=$W/hnx/lib:$LD_LIBRARY_PATH
cd $W/hover_next_inference
declare -A MAP=([cv2]=opencv-python-headless [skimage]=scikit-image [sklearn]=scikit-learn [PIL]=pillow [yaml]=pyyaml [segmentation_models_pytorch]=segmentation-models-pytorch==0.1.0 [pretrainedmodels]=pretrainedmodels [efficientnet_pytorch]=efficientnet-pytorch)
for i in $(seq 1 25); do
  m=$($P -c "import main" 2>&1 | grep -oP "No module named '\K[^'.]+" | head -1)
  [ -z "$m" ] && break
  pk=${MAP[$m]:-$m}; echo "installing $pk for $m"
  $P -m pip install -q --no-cache-dir --no-deps "$pk" 2>&1 | tail -1 || true
  $P -c "import $m" 2>/dev/null || $P -m pip install -q --no-cache-dir "$pk" 2>&1 | tail -1
done
$P -c "import main" 2>&1 | tail -5
$P main.py --help 2>&1 | tail -60
mkdir -p $W/bach_test; ls $W/datasets/bach/ICIAR2018_BACH_Challenge/Photos/InSitu/*.tif | head -2 > $W/bach_test/list.txt; cat $W/bach_test/list.txt
nvidia-smi --query-gpu=name --format=csv
time $P main.py --input $W/bach_test/list.txt --output_root $W/bach_test/out --cp lizard_convnextv2_large --tta 4 --inf_workers 16 --pp_tiling 8 --pp_workers 16 2>&1 | tail -30
find $W/bach_test/out | head -30
echo HNX_TEST_DONE
