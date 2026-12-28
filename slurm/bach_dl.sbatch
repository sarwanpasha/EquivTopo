#!/bin/bash
#SBATCH -J equivTopo_bach_dl
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH -t 03:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
D=/path/to/EquivTopo_work/datasets/bach; mkdir -p $D; cd $D
wget -q -c "https://zenodo.org/records/3632035/files/ICIAR2018_BACH_Challenge.zip?download=1" -O ICIAR2018_BACH_Challenge.zip
ls -l ICIAR2018_BACH_Challenge.zip; md5sum ICIAR2018_BACH_Challenge.zip
unzip -l ICIAR2018_BACH_Challenge.zip | awk '{print $4}' | grep -v '^$' | sed 's|/[^/]*$||' | sort | uniq -c | sort -rn | head -20
unzip -q -o ICIAR2018_BACH_Challenge.zip '*Photos*' -d .
find . -path '*Photos*' -name '*.tif' | sed 's|.*/Photos/||' | cut -d/ -f1 | sort | uniq -c
find . -path '*Photos*' -name '*.csv' | head
echo BACH_DL_DONE
