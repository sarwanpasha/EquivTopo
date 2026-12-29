#!/bin/bash
# tiling -> HoVer-NeXt -> ring features for the four further cohorts (prereg_more.txt); every job is an sbatch job named equivTopo_*
cd ~/EquivTopo; source ~/EquivTopo/extenv.sh
sb(){ $S "cd ~/EquivTopo && sbatch --parsable $*" 2>/dev/null | grep -E '^[0-9]+$'; }
grep -q hancock hnx2npz.py || sed -i 's/"surgen", "cscc"):/"surgen", "cscc", "cptac", "orionfull", "impress", "hancock"):/' hnx2npz.py; echo "hnx2npz hancock lines: $(grep -c hancock hnx2npz.py)"
go(){ # dataset, tiling hours, shards
  mkdir -p $W/datasets/$1
  A=$(sb -J equivTopo_tiles_$1 -t $2:00:00 run.sbatch j_tiles_$1.sh); G=""
  for i in $(seq 0 $(($3-1))); do G="$G:$(sb -J equivTopo_$1seg$i -p gg -t 05:30:00 --dependency=afterok:$A --export=ALL,DS=$1,SHARD=$i,NSHARD=$3,K=40 seg.sbatch)"; done
  C=$(sb -J equivTopo_post_$1 -t 03:00:00 --dependency=afterany$G --export=ALL,DS=$1 run.sbatch j_post_more.sh); echo "$1 tiles $A seg $G post $C"; }
for a in "$@"; do go $a; done
