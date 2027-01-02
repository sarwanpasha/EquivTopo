source ~/EquivTopo/extenv.sh; [ -f breast_outcome_out.txt ] && { echo 'output exists: one look only'; exit 1; }
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 P=100 ./py breast_outcome.py $EXT/mx/breast/MBTMEIMCPublic/SingleCells.csv fetch:$EXT/mx/breast/metabric_clinical.csv 20 > breast_outcome_out.txt 2>&1; cut -c1-400 breast_outcome_out.txt
