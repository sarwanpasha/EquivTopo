source ~/EquivTopo/extenv.sh
./py -c "import tifffile" 2>/dev/null || { export PYTHONPATH=$W/tf:$PYTHONPATH; }
./py imc3d_gate.py $EXT/mx/imc3d > imc3d_gate_out.txt 2>&1
