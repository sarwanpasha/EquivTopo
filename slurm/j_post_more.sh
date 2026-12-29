# usage: run.sbatch with DS exported: nuclei tables and ring features (no outcome is read here)
./py hnx2npz.py $DS 2>&1 | tail -1
./py hole_fill.py $DS 2>&1 | tail -2
