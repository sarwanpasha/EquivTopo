#!/bin/bash
#SBATCH -J equivTopo_download
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 06:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
W=/path/to/EquivTopo_work
D=$W/datasets; mkdir -p $D/{pannuke,lizard,monusac,monuseg,nucls}
# wait for env (pip pkgs) up to 60 min
for i in $(seq 1 120); do [ -x $W/env/bin/python ] && $W/env/bin/python -c "import huggingface_hub, gdown" 2>/dev/null && break; sleep 30; done
P=$W/env/bin/python
echo "== PanNuke"; cd $D/pannuke
for f in 1 2 3; do [ -f fold_$f.zip ] || wget -q -L -c "https://warwick.ac.uk/fac/cross_fac/tia/data/pannuke/fold_$f.zip"; [ -d "Fold $f" ] || unzip -q -o fold_$f.zip; done; ls -la; du -sh .
echo "== Lizard"; cd $D/lizard
for f in lizard_images1.zip lizard_images2.zip lizard_labels.zip overlay.zip; do [ -f $f ] || wget -q -L -c "https://warwick.ac.uk/fac/cross_fac/tia/data/lizard/$f" || echo "FAIL $f"; done
for f in *.zip; do unzip -q -o $f; done; ls -la; du -sh .
echo "== MoNuSAC"; cd $D/monusac; $P -c "from huggingface_hub import snapshot_download as s; s('RationAI/MoNuSAC', repo_type='dataset', local_dir='.')"; find . -maxdepth 3 | head -30
echo "== MoNuSeg"; cd $D/monuseg; $P -c "from huggingface_hub import snapshot_download as s; s('RationAI/MoNuSeg', repo_type='dataset', local_dir='.')"; find . -maxdepth 3 | head -30
echo "== NuCLS"; cd $D/nucls; $W/env/bin/gdown --folder "https://drive.google.com/drive/folders/1eGlF9Dgu3WMEik4fqj0wJ13LKVufsfZ0" -O corrected/ 2>&1 | tail -15; find . -maxdepth 4 -type d | head; find . -type f | wc -l
du -sh $D/*
echo DL_DONE
