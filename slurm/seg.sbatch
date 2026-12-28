#!/bin/bash
#SBATCH -J equivTopo_seg
#SBATCH -A YOUR_ALLOCATION
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
# usage: sbatch -p gg -t 05:30:00 --export=ALL,DS=bracs,SHARD=0,NSHARD=8,K=40 seg.sbatch
# K single-threaded HoVer-NeXt processes per node (multi-threaded OpenMP + forked loader workers deadlocks).
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
W=/path/to/EquivTopo_work; P=$W/hnx/bin/python; export LD_LIBRARY_PATH=$W/hnx/lib:$LD_LIBRARY_PATH
K=${K:-40}
L=$W/datasets/$DS/png05_list.txt; OUT=$W/datasets/$DS/hnx_out; SL=$W/datasets/$DS/seg_lists/$SLURM_JOB_ID; mkdir -p $OUT $SL
awk -v s=$SHARD -v n=$NSHARD 'NR%n==s' $L | while read f; do b=$(basename "$f" .png); [ -f "$OUT/$b/class_inst.json" ] || echo "$f"; done > $SL/todo.txt
echo "shard $SHARD/$NSHARD: $(wc -l < $SL/todo.txt) images, $K workers on $(hostname)"
split -n r/$K -d -a 3 --additional-suffix=.txt $SL/todo.txt $SL/part_
H=$W/hover_next_inference
for p in $SL/part_*.txt; do
  [ -s "$p" ] || continue
  i=$(basename $p .txt); mkdir -p $SL/wd_$i
  # own working dir per worker: inference.py writes a temporary cache.zip into the cwd
  ( cd $SL/wd_$i && $P $H/main.py --input $p --output_root $OUT --cp $H/lizard_convnextv2_large --tta 4 --overlap 0.5 --inf_workers 1 --pp_workers 2 --pp_tiling 4 --batch_size 16 > $SL/log_$i.txt 2>&1 ) &
done
while [ $(jobs -r | wc -l) -gt 0 ]; do sleep 120; echo "$(date +%H:%M) done=$(ls $OUT/*/class_inst.json 2>/dev/null | wc -l) running=$(jobs -r | wc -l)"; done
wait
echo SEG_DONE
