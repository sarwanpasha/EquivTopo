# HiGINE (MIDA-group/HiGINE, MIT) with its released IMC settings and its own five folds, CPU
source ~/EquivTopo/extenv.sh
cd $W/HiGINE; PY=$W/hgenv/bin/python; export OMP_NUM_THREADS=32 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONPATH=src; set -e
mkdir -p data/imc/raw; L=$(dirname $(find $EXT/mx/lung -maxdepth 3 -type d -name LUAD_IMC_CellType | head -1)); [ -e data/imc/raw/LungData ] || ln -s "$L" data/imc/raw/LungData
$PY scripts/download_IMC_data.py 2>&1 | tail -4; rm -rf samples results
for s in subsample make_graphs train_subgraphs train_coregraphs aggregation_patient shallowlearning_baseline; do echo "== $s $(date +%T)"; $PY src/$s.py --parameters-file settings/imc/$s.yaml > ~/EquivTopo/higine_$s.txt 2>&1 || { tail -5 ~/EquivTopo/higine_$s.txt; echo FAILED $s; exit 1; }; done; echo HIGINE_DONE
