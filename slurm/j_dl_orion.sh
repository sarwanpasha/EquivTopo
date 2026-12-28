D=/path/to/scratch/equivTopo_ext/orion_full; mkdir -p $D; cd $D
S5=$W/env/bin/s5cmd; [ -x $S5 ] || S5=$(find $W/env -name s5cmd -type f | head -n 1)
$S5 --no-sign-request ls 's3://lin-2023-orion-crc/*' > top.txt 2>&1; $S5 --no-sign-request ls 's3://lin-2023-orion-crc/data/*' > keys.txt 2>&1
wc -l top.txt keys.txt; grep -v -E 'zlib.ome.tiff|mask.ome' keys.txt | head -n 80; grep -i -E 'csv|xlsx|tsv|json|txt|md' top.txt keys.txt | grep -v -E 'P[0-9]+_S' | head -n 40
$S5 --no-sign-request cp 's3://lin-2023-orion-crc/data/*/*registered.ome.tif' he/ > cp.log 2>&1
for k in $(grep -h -i -o -E '[^ ]*(clinical|metadata|patient|outcome|survival)[^ ]*' top.txt keys.txt | sort -u | head -n 20); do $S5 --no-sign-request cp "s3://lin-2023-orion-crc/$k" meta/ >> cp.log 2>&1; done
echo "ORION_DL_DONE $(du -sh he | cut -f1) files=$(find he -type f | wc -l)"; tail -n 3 cp.log
