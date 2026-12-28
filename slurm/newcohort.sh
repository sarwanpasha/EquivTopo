#!/bin/bash
# usage: newcohort.sh <lower> <UPPER> <nseg>   e.g. newcohort.sh esca ESCA 3
# Same frozen pipeline as STAD: download -> tiles -> HoVer-NeXt (Lizard) -> nuclei -> topofeat -> hole_fill -> holes_assoc
c=$1; C=$2; N=$3; W=/path/to/EquivTopo_work
S='ssh -S /path/to/home/.ssh/equivtopo_cm LOGIN_NODE'
sb(){ $S "cd ~/EquivTopo && sbatch --parsable $*" 2>/dev/null | grep -E '^[0-9]+$'; }
mkdir -p $W/datasets/$c
sed -e "s/TCGA-STAD/TCGA-$C/g" -e "s/stad_tcga/${c}_tcga/g" -e "s/tcga_stad/tcga_$c/g" -e "s/stad_dl/${c}_dl/g" stad_dl.sbatch > ${c}_dl.sbatch
for f in tiles.py tiles.sbatch labels.py clinical.py topofeat.py; do
  sed -e "s/tcga_stad/tcga_$c/g" -e "s/stad_tcga/${c}_tcga/g" -e "s#datasets/stad#datasets/$c#g" -e "s/stad_tiles/${c}_tiles/g" -e "s/stadtiles/${c}tiles/g" stad_$f > ${c}_$f
done
echo "== $c: residual 'stad' mentions:"; grep -c -i stad ${c}_dl.sbatch ${c}_tiles.py ${c}_tiles.sbatch ${c}_labels.py ${c}_clinical.py ${c}_topofeat.py
$S "cd ~/EquivTopo && ./py ${c}_clinical.py" 2>&1 | tail -2
D=$(sb ${c}_dl.sbatch); echo dl $D
T=$(sb --dependency=afterok:$D ${c}_tiles.sbatch); echo tiles $T
G=""
for i in $(seq 0 $((N-1))); do j=$(sb -J equivTopo_${c}seg$i -p gg -t 05:30:00 --dependency=afterok:$T --export=ALL,DS=$c,SHARD=$i,NSHARD=$N,K=40 seg.sbatch); G="$G:$j"; done; echo seg $G
P=$(sb -J equivTopo_${c}post --dependency=afterany$G --export=ALL,DS=$c post.sbatch); echo post $P
