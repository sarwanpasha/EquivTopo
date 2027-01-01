# one look: runs the pre-specified lung analysis once (prereg_multiplex.txt)
source ~/EquivTopo/extenv.sh; [ -f lung_primary_out.txt ] && { echo 'output exists: one look only'; exit 1; }
./py lung_features.py $EXT/mx/lung imc_5parts.csv $W/datasets/lungmx > lung_features_out.txt 2>&1; tail -n 9 lung_features_out.txt | cut -c1-300
grep -q FEATURES_OK lung_features_out.txt || exit 1
OMP_NUM_THREADS=1 P=20 ./py mx_eval.py $W/datasets/lungmx_primary.npz 20 > lung_primary_out.txt 2>&1; cat lung_primary_out.txt
echo EXPLORATORY all cell types as walls; OMP_NUM_THREADS=1 P=20 ./py mx_eval.py $W/datasets/lungmx_allwalls.npz 20 > lung_allwalls_out.txt 2>&1; cat lung_allwalls_out.txt
