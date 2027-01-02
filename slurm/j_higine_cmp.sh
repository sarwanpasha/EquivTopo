source ~/EquivTopo/extenv.sh; [ "$(ls $W/HiGINE/rep/*/out/train_coregraphs/predictions_hbest_test_split_?.csv 2>/dev/null | wc -l)" = 50 ] || { echo INCOMPLETE; exit 1; }
OMP_NUM_THREADS=1 P=10 ./py higine_compare.py $W/datasets/lungmx_primary.npz $W/HiGINE > higine_compare_out.txt 2>&1; rc=$?; cat higine_compare_out.txt
[ $rc = 0 ] || { echo COMPARE_FAILED; exit 1; }
