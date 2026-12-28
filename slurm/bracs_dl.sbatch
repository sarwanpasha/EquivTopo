#!/bin/bash
#SBATCH -J equivTopo_bracs_dl
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 10:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
D=/path/to/EquivTopo_work/datasets/bracs; mkdir -p $D; cd $D
U="ftp://utente_reader:ICAR-CNR@histoimage.na.icar.cnr.it"
echo "== listing"; curl -s --max-time 60 "$U/" | head -20
curl -s --max-time 60 "$U/BRACS_RoI/" | head -20
echo "== summary + RoI set"
wget -q -nc "$U/BRACS.xlsx" || curl -s -o BRACS.xlsx "$U/BRACS.xlsx"
wget -q -r -nH -np -c --tries=5 "$U/BRACS_RoI/"
ls -la; du -sh BRACS_RoI 2>/dev/null
find BRACS_RoI -name '*.png' | sed 's|BRACS_RoI/[^/]*/||' | awk -F/ '{print $1}' | sort | uniq -c
find BRACS_RoI -maxdepth 3 -type d | head -40
echo BRACS_DL_DONE
