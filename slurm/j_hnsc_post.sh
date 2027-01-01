# replaces post.sbatch for hnsc: no exploratory outcome model may run on this cohort
./py hnx2npz.py hnsc 2>&1 | tail -1
./py hole_fill.py hnsc 2>&1 | tail -2
./py validate_hnsc.py hnsc
