[ -f imc3d_enclosure_out.txt ] && { echo "output exists: one run only"; exit 1; }
source ~/EquivTopo/extenv.sh
./py imc3d_enclosure.py $EXT/mx/imc3d > imc3d_enclosure_out.txt 2>&1
