source ~/EquivTopo/extenv.sh; OMP_NUM_THREADS=1 ./py lung_fibre.py $EXT/mx/lung $W/datasets/lung_fibre.npz > lung_fibre_out.txt 2>&1; tail -n 12 lung_fibre_out.txt
