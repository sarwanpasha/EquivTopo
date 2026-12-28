#!/bin/bash
#SBATCH -J equivTopo_lizard_dl
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 02:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
D=/path/to/EquivTopo_work/datasets/lizard
rm -f $D/*.zip; mkdir -p $D; cd $D
wget -q -c "https://zenodo.org/records/10636591/files/lizard_mitosis.zip?download=1" -O lizard_mitosis.zip
ls -l lizard_mitosis.zip; md5sum lizard_mitosis.zip
unzip -q -o lizard_mitosis.zip -d lizard_mitosis
find lizard_mitosis -maxdepth 4 | head -40
find lizard_mitosis -type f | sed 's/.*\.//' | sort | uniq -c
LD_LIBRARY_PATH=/path/to/EquivTopo_work/env/lib /path/to/EquivTopo_work/env/bin/python - <<'EOF'
import glob, numpy as np, os
for f in sorted(glob.glob('lizard_mitosis/**/*', recursive=True)):
    if f.endswith('.npy'):
        a = np.load(f, mmap_mode='r', allow_pickle=True); print(f, a.shape, a.dtype)
    elif f.endswith('.csv') or f.endswith('.txt'):
        print(f); print(open(f).read()[:600])
EOF
echo LIZ_DONE
