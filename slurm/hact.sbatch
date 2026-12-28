#!/bin/bash
#SBATCH -J equivTopo_hact
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 24:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
cd $HOME/EquivTopo
C=/path/to/EquivTopo_work/cache
./py -c "import torchvision" 2>/dev/null || ./py -m pip install --no-cache-dir --no-deps torchvision --index-url https://download.pytorch.org/whl/cu126
for ds in monuseg monusac pannuke; do
  until [ -f $C/$ds.pt ]; do sleep 120; done
  [ -f $C/hact_$ds.pt ] || ./py -u hact.py --extract $ds
done
# train the three datasets concurrently on the one GPU
export OMP_NUM_THREADS=40
for ds in monuseg monusac pannuke; do ./py -u hact.py --train $ds > logs/hact_train_$ds.log 2>&1 & done
wait
echo HACT_DONE
