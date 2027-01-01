# REPS exported, e.g. "0 1 2 3": one process group per repeat, 34 threads each
source ~/EquivTopo/extenv.sh; cd $W/HiGINE; PY=$W/hgenv/bin/python; export OMP_NUM_THREADS=30 PYTHONPATH=src CUBLAS_WORKSPACE_CONFIG=:4096:8
run(){ r=$1; $PY ~/EquivTopo/higine_folds.py $W/datasets/lungmx_primary.npz $r && for s in train_subgraphs train_coregraphs; do $PY src/$s.py --parameters-file rep/$r/$s.yaml > rep/$r/$s.log 2>&1 || { echo "rep $r FAILED $s"; tail -3 rep/$r/$s.log; return 1; }; done; echo "rep $r OK $(date +%T)"; }
i=0; for r in $REPS; do taskset -c $((i*36))-$((i*36+35)) bash -c "$(declare -f run); W=$W PY=$PY; run $r" & i=$((i+1)); done; wait
