#!/bin/bash
# submit the external-cohort pipelines (prereg_external.txt); every job is an sbatch job named equivTopo_*
cd ~/EquivTopo; W=/path/to/EquivTopo_work
S='ssh -S /path/to/home/.ssh/equivtopo_cm LOGIN_NODE'
sb(){ $S "cd ~/EquivTopo && sbatch --parsable $*" 2>/dev/null | grep -E '^[0-9]+$'; }
for d in orion surgen cscc; do mkdir -p $W/datasets/$d; done
grep -q orion hnx2npz.py || sed -i 's/"paad", "ucec"):/"paad", "ucec", "orion", "surgen", "cscc"):/' hnx2npz.py; echo "hnx2npz orion lines: $(grep -c orion hnx2npz.py)"
seg(){ sb -J equivTopo_$1seg$2 -p gg -t 05:30:00 --dependency=$5 --export=ALL,DS=$1,SHARD=$2,NSHARD=$3,K=$4 seg.sbatch; }
A=$(sb -J equivTopo_orionprep -t 02:00:00 run.sbatch j_orion_prep.sh); B=$(seg orion 0 1 40 afterok:$A)
C=$(sb -J equivTopo_orionpost -t 02:00:00 --dependency=afterany:$B run.sbatch j_orion_post.sh); echo "orion prep $A seg $B post $C"
A=$(sb -J equivTopo_cscctiles -t 03:00:00 run.sbatch j_cscc_tiles.sh); B=$(seg cscc 0 1 40 afterok:$A)
C=$(sb -J equivTopo_csccpost -t 02:00:00 --dependency=afterany:$B run.sbatch j_cscc_post.sh); echo "cscc tiles $A seg $B post $C"
T1=$(sb -J equivTopo_surgentiles1 -t 06:00:00 run.sbatch j_surgen_tiles.sh); G1=""
for i in 0 1 2 3 4; do G1="$G1:$(seg surgen $i 5 40 afterok:$T1)"; done
DL=$(sb -J equivTopo_surgendl -t 36:00:00 run.sbatch j_surgen_dl.sh)
T2=$(sb -J equivTopo_surgentiles2 -t 06:00:00 --dependency=afterany:$DL$G1 run.sbatch j_surgen_tiles.sh); G2=""
for i in 0 1 2 3 4; do G2="$G2:$(seg surgen $i 5 40 afterok:$T2)"; done
P=$(sb -J equivTopo_surgenpost -t 03:00:00 --dependency=afterany$G2 run.sbatch j_surgen_post.sh)
echo "surgen tiles1 $T1 seg1 $G1 dl $DL tiles2 $T2 seg2 $G2 post $P"
