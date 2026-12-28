#!/bin/bash
#SBATCH -J equivTopo_ext_dl
#SBATCH -A YOUR_ALLOCATION
#SBATCH -p gg
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -t 24:00:00
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
# Public external cohorts: Orion-CRC crops (H&E + CD8a/CD3e/PanCK IF, same section), SurGen SR386 (CRC, 5-year survival), Histo-Miner cSCC (anti-PD-1 response)
E=/path/to/scratch/equivTopo_ext; mkdir -p $E/orion $E/surgen/wsi $E/cscc; cd $E
export HF_HOME=/path/to/EquivTopo_work/hf
( /path/to/EquivTopo_work/env/bin/python -c "
from huggingface_hub import snapshot_download
print(snapshot_download('csmp-hub/orion-crc', repo_type='dataset', local_dir='$E/orion'))" > orion_dl.log 2>&1; echo ORION_DONE; du -sh orion ) &
( cd cscc && curl -s -L -C - -o cSCC_CPI.zip https://zenodo.org/api/records/13986860/files/cSCC_CPI.zip/content && for f in $(curl -s https://zenodo.org/api/records/13986860 | /path/to/EquivTopo_work/env/bin/python -c "import json,sys; [print(f['key']) for f in json.load(sys.stdin)['files'] if not f['key'].endswith('.zip')]"); do curl -s -L -o "$f" "https://zenodo.org/api/records/13986860/files/$f/content"; done; ls -la; unzip -q -o cSCC_CPI.zip; echo CSCC_DONE; du -sh . ) &
( cd surgen && git clone --depth 1 https://github.com/CraigMyles/SurGen-Dataset.git repo > /dev/null 2>&1; ls repo/reproducibility/dataset_csv
  curl -s https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR386_WSIs/ | grep -o 'href="[^"]*\.czi"' | sed 's/href="//;s/"//' | sort -u > list.txt; wc -l list.txt
  cat list.txt | xargs -P 12 -I{} curl -s -L -C - -o wsi/{} https://ftp.ebi.ac.uk/biostudies/fire/S-BIAD/285/S-BIAD1285/Files/SR386_WSIs/{}
  echo SURGEN_DONE; ls wsi | wc -l; du -sh wsi ) &
wait; echo EXT_DL_DONE
