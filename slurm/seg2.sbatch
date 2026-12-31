#!/bin/bash
#SBATCH -J equivTopo_seg
#SBATCH -A YOUR_ALLOCATION
#SBATCH -N 1 -n 1
#SBATCH --cpus-per-task=144
#SBATCH -o /path/to/home/EquivTopo/logs/%x_%j.out
# like seg.sbatch, but a worker that crashes is restarted on its remaining images; an image that crashes a worker twice is skipped and listed.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
W=/path/to/EquivTopo_work; P=$W/hnx/bin/python; export LD_LIBRARY_PATH=$W/hnx/lib:$LD_LIBRARY_PATH
K=${K:-40}; H=$W/hover_next_inference
L=$W/datasets/$DS/png05_list.txt; OUT=$W/datasets/$DS/hnx_out; SL=$W/datasets/$DS/seg_lists/$SLURM_JOB_ID; mkdir -p $OUT $SL; SK=$W/datasets/$DS/seg_skipped.txt; touch $SK
awk -v s=$SHARD -v n=$NSHARD 'NR%n==s' $L | while read f; do b=$(basename "$f" .png); [ -s "$OUT/$b/class_inst.json" ] || grep -qxF "$f" $SK || echo "$f"; done > $SL/todo.txt
echo "shard $SHARD/$NSHARD: $(wc -l < $SL/todo.txt) images, $K workers on $(hostname)"
split -n r/$K -d -a 3 --additional-suffix=.txt $SL/todo.txt $SL/part_
work(){ p=$1; i=$(basename $p .txt); mkdir -p $SL/wd_$i; last=""
  for it in $(seq 1 80); do r=$SL/rem_$i.txt; : > $r
    while read f; do b=$(basename "$f" .png); [ -s "$OUT/$b/class_inst.json" ] || grep -qxF "$f" $SK || echo "$f" >> $r; done < $p
    [ -s $r ] || break; first=$(head -n 1 $r)
    if [ "$first" = "$last" ]; then echo "$first" >> $SK; sed -i 1d $r; [ -s $r ] || break; fi
    last=$(head -n 1 $r); rm -f $SL/wd_$i/cache.zip
    ( cd $SL/wd_$i && $P $H/main.py --input $r --output_root $OUT --cp $H/lizard_convnextv2_large --tta 4 --overlap 0.5 --inf_workers 1 --pp_workers 2 --pp_tiling 4 --batch_size 16 >> $SL/log_$i.txt 2>&1 )
  done; }
for p in $SL/part_*.txt; do [ -s "$p" ] && work $p & done
while [ $(jobs -r | wc -l) -gt 0 ]; do sleep 300; echo "$(date +%H:%M) done=$(find $OUT -name class_inst.json -size +0 | wc -l) running=$(jobs -r | wc -l) skipped=$(wc -l < $SK)"; done
wait; echo SEG_DONE
